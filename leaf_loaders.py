import torch
from datasets import Dataset, load_dataset, load_from_disk
from torch.utils.data import DataLoader

from typing import Tuple, Optional
import torchvision.transforms as transforms #type:ignore
from torchvision.transforms.v2 import Transform, ToImage, Compose, ConvertImageDtype
from string import printable
from flwr.common import NDArray
import random
import json
import os
import hashlib
from tqdm import tqdm
import pickle

BatchType = dict[str, list[torch.Tensor]]
StandardDataLoader = DataLoader[BatchType]
DictDataset = dict[str, list[NDArray]]

# Three types of partitioning:
#  - Pre-defined
#  - Iid (heterogenous numbers)
#  - Non-Iid

BATCH_SIZE = 128

def partition_by(n, weights):
    R = [ int(n * w) for w in weights ]
    remainder = int(n - sum(R))
    for i in range(remainder): R[i] += 1
    return R

class XrayGenerator():
    def __init__(self, indices):
        self.indices = indices
        self.filenames = sorted(os.listdir("data/cxr8"))

    def gen(self):
        for idx in range(len(self.indices)):
            data_path = f"data/cxr8/{self.filenames[self.indices[idx]]}"
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
            data_ = {
                'x' : data['x'],
                'y' : data['y']
                #'y_' : data['y_'],
                #'gender' : data['Patient Gender'],
                #'age': data['Patient Age'],
                #'identity': data['Patient ID']
            }
            assert (data_['x'].shape == (224,224) and data_['y'].shape == (8,)), f"{data_['x'].shape, data_['y']}"
            data_['x'] = data_['x'].reshape((1,224,224)).repeat(3, axis = 0).astype(float)
            #print (data_['x'].shape)
            yield data_

class GenericGenerator():
    def __init__(self, indices, data):
        self.indices = indices
        self.data= data

    def gen(self):
        for i in self.indices:
            yield {
                'x': self.data['x'][i],
                'y': self.data['y'][i]
            }


from datasets.utils.logging import disable_progress_bar, enable_progress_bar
class PartitionedDataset:
    # data should be a dictionary with keys 'x' and 'y'. For each sample, the input is stored in x and the target output in y.
    # Other keys can be included for other attributes of each sample, and these can be used as a basis for non-iid partitioning.
    def __init__(self,
                 data: DictDataset,
                 test_set: Optional[list[int]] = None,
                 client_partitions: Optional[list[list[int]]] = None,
                 transform_train: Optional[Transform] = None,
                 transform_test: Optional[Transform] = None,
                 ds_name: str = "",
                 random_seed: int = 1337):
        self.ds_name = ds_name
        self.data = data
        self.N = len(data['x'])
        self.predefined_partition = client_partitions
        self.predefined_test_set = test_set
        self.in_predefined_test = None
        if test_set is not None:
            self.in_predefined_test = [False] * self.N
            for i in test_set: self.in_predefined_test[i] = True
        self.transform_train = transform_train
        self.transform_test = transform_test
        self.partitionings = {}
        self.most_recent_tsize = 200
        self.random_seed = random_seed
        if self.ds_name == 'femnist':
            self.base_ds = load_dataset('flwrlabs/femnist', split='train').rename_column('image', 'x').rename_column('character', 'y')

    def apply_transforms_test(self, batch):
        if self.transform_test is not None:
            batch["x"] = [self.transform_test(x) for x in batch["x"]]
        return batch
    
    def apply_transforms_train(self, batch):
        if self.transform_train is not None:
            batch["x"] = [self.transform_train(x) for x in batch["x"]]
        return batch
    
    def _sets_to_loaders(self, train_ds, val_ds, test_ds, skip_test = False):
        def tensorify_img(batch: BatchType):
            new_batch: BatchType = {}
            transforms = Compose([ToImage(), ConvertImageDtype()])
            new_batch["x"] = torch.tensor(np.array([ transforms(series) for series in batch["x"]]))
            new_batch["y"] = [ torch.tensor(series) for series in batch["y"]]
            return new_batch
        def tensorify(batch: BatchType):
            new_batch: BatchType = {}
            new_batch["x"] = [ torch.tensor(series) for series in batch["x"]]
            new_batch["y"] = [ torch.tensor(series) for series in batch["y"]]
            return new_batch
        tensorification = tensorify_img if self.ds_name in ["femnist"] else tensorify
        #print ("mapping...")
        #disable_progress_bar()
        train_ds = train_ds.map(tensorification, batched = True, batch_size = 32, num_proc = 4)
        val_ds = val_ds.map(tensorification, batched = True, batch_size = 32, num_proc = 4)
        #enable_progress_bar()
        #print ("mapping done!")
        if skip_test:
            test_ds = None
        else:
            test_ds = test_ds.map(tensorification, batched = True, batch_size = 32, num_proc = 4)
            test_ds.set_format(type="torch", columns=["x","y"])

        train_ds.set_format(type="torch", columns=["x","y"])
        val_ds.set_format(type="torch", columns=["x","y"])

        class PadSequence:
            def __call__(self, batch):
                batch = sorted(batch, key=lambda b:len(b["x"]), reverse=True)
                new_batch = {
                    "x": [b["x"] for b in batch],
                    "y": [b["y"] for b in batch]
                }
                lens = [len(b["x"]) for b in batch]
                for i,s in enumerate(new_batch["x"]):
                    assert len(s.shape) == 2 and s.shape[0] > 0 and s.shape[1] == 100, f"ASS FAIL AT {i} {s.shape}"
                new_batch["x"] = torch.nn.utils.rnn.pad_sequence(new_batch["x"], batch_first=True)
                new_batch["x"] = torch.nn.utils.rnn.pack_padded_sequence(new_batch["x"], lens, batch_first=True)
                new_batch["y"] = torch.tensor(new_batch["y"])
                return new_batch
        
        trainloader: StandardDataLoader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True, prefetch_factor=5, pin_memory=True) #type:ignore
        valloader: StandardDataLoader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=4, persistent_workers=True, prefetch_factor=5, pin_memory=True) #type:ignore
        if skip_test: testloader = None
        else: testloader: StandardDataLoader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=4, persistent_workers=True, prefetch_factor=5, pin_memory=True) #type:ignore
        
        return trainloader, valloader, testloader
    
    def _indices_to_loaders(self, train_indices, test_indices, val_split, skip_test = False):
        if self.ds_name == 'cxr8':
            train_ds = Dataset.from_generator(XrayGenerator(train_indices).gen)
            test_ds = Dataset.from_generator(XrayGenerator(test_indices).gen)
        elif self.ds_name == 'femnist':
            train_ds = self.base_ds.select(train_indices)
            test_ds = self.base_ds.select(test_indices)
        else:
            #train_ds = Dataset.from_generator(GenericGenerator(train_indices, self.data).gen)
            #test_ds = Dataset.from_generator(GenericGenerator(test_indices, self.data).gen)

            train_dict = {
                k: [self.data[k][i] for i in train_indices]
                for k in self.data.keys()
            }
            test_dict = {
                k: [self.data[k][i] for i in test_indices]
                for k in self.data.keys()
            }
            
            m = hashlib.sha256()
            m.update(str(train_dict['y']).encode())
            ds_fp =  m.hexdigest()
            ds_path_train = f"/data/huggingface/datasets/cache-{ds_fp}"
            if not os.path.exists(ds_path_train):
                train_ds = Dataset.from_dict(train_dict)
                train_ds.save_to_disk(ds_path_train)
            m = hashlib.sha256()
            m.update(str(test_dict['y']).encode())
            ds_fp =  m.hexdigest()
            ds_path_test = f"/data/huggingface/datasets/cache-{ds_fp}"
            if not os.path.exists(ds_path_test):
                test_ds = Dataset.from_dict(test_dict)
                test_ds.save_to_disk(ds_path_test)

            train_ds, test_ds = load_from_disk(ds_path_train), load_from_disk(ds_path_test)
            
        train_ds = train_ds.train_test_split(test_size=val_split, seed=1337)
        return self._sets_to_loaders(train_ds['train'], train_ds['test'], test_ds, skip_test)
    
    def _subsample_predef(self, test_split: float):
        spec_key = ("PREDEF", test_split) 
        if spec_key in self.partitionings:
            parts, test_set = self.partitionings[spec_key]
        else:
            test_set = []
            parts = []
            num_partitions = len(self.predefined_partition)
            for p in tqdm(range(num_partitions)):
                parts.append([])
                cN = len(self.predefined_partition[p])
                random.seed(self.random_seed)
                test_idxs = random.sample(range(cN), int(cN * test_split))
                in_test = [False] * cN
                for i in test_idxs: in_test[i] = True
                for i,v in enumerate(self.predefined_partition[p]):
                    if in_test[i]: test_set.append(v)
                    else: parts[-1].append(v)
            self.partitionings[spec_key] = parts, test_set
        return parts, test_set

    def get_predefined_partition(self, partition_id, test_split: Optional[float] = None, val_split: float = 0.1):
        # if we choose both the test set and client partitions by sampling, then elements of the predefined
        # test set may end up in the training data. However, there should be no overlap between the predefined
        # client partitions and predefined test set - if we choose the test set by sampling but use predef client
        # partitions, the test set will be subsampled from client partitions, so elements of the predef test
        # set will not appear in the training data, resulting in less training data used in total. 
        # This is due to the fact that it the predef test set is often semantically distinct from any one client
        # (e.g. Shakespeare uses each play as a client, with a final play kept aside as the test set - there is no
        # coherent way to assign these test points to the clients without resampling client data).
        #
        # Notice that using a predefined test set which is not subsampled from the clients will not test the performance
        # of the model on the traditional federated global objective (average of client objectives), but rather its
        # generalisation ability.

        if self.predefined_partition is None:
            raise ValueError("Must pre-define client partitions")
        if test_split is None and self.predefined_test_set is None:
            raise ValueError("Must either pre-define a test set, or provide a test split")
        
        if test_split is not None:
            parts, test_set = self._subsample_predef(test_split)
            return self._indices_to_loaders(parts[partition_id], test_set, val_split)
        else:
            return self._indices_to_loaders(self.predefined_partition[partition_id], self.predefined_test_set, val_split)
    
        
    def _get_test_indices(self, test_split: float) -> list[int]:
        N_test = int(self.N * test_split)
        random.seed(self.random_seed)
        test_set = random.sample(range(self.N), N_test)
        in_test = [False] * self.N
        for i in test_set: in_test[i] = True
        return test_set, in_test

    def get_non_iid_partition(self, partition_id, num_partitions, split_by: str, test_split: Optional[float] = None, val_split: float = 0.25, dirichlet_alpha: float = 0.5):
        # if test_split is None, will try to use the predefined test partition, and throw an error
        # if one does not exist.
        if test_split is None and self.predefined_test_set is None:
            raise ValueError("Must either pre-define a test set, or provide a test split")
        if split_by not in self.data:
            raise ValueError(f"Invalid split_by value: {split_by}. Must be one of {list(self.data.keys())}")
        
        spec_key = ("DIR", num_partitions, test_split, split_by, dirichlet_alpha)
        if spec_key in self.partitionings:
            return self.partitionings[spec_key][0][partition_id], self.partitionings[spec_key][1][partition_id], self.partitionings[spec_key][2]
        else:
            test_set, in_test = (self.predefined_test_set, self.in_predefined_test) if test_split is None else self._get_test_indices(test_split)
            
            train_members = len(self.data["x"]) - len(test_set)
            print ("PARTITIONER TOTAL BATCHES:", (train_members * (1 - val_split)) // BATCH_SIZE)
            self.most_recent_tsize = (train_members * (1 - val_split)) // BATCH_SIZE

            class_members = {}
            for i in range(self.N):
                if in_test[i]: continue
                c_class = self.data[split_by][i]
                if c_class not in class_members: class_members[c_class] = []
                class_members[c_class].append(i)
            
            parts = [[] for _ in range(num_partitions)]
            np.random.seed(self.random_seed)
            random.seed(self.random_seed)

            if dirichlet_alpha < 1e-6:
                part_idx = 0
                for c_class in class_members:
                    parts[part_idx] += class_members[c_class]
                    part_idx = (part_idx + 1) % num_partitions                
            else:
                for c_class in class_members:
                    cnts = partition_by(len(class_members[c_class]), np.random.dirichlet([dirichlet_alpha] * num_partitions))
                    print ("CNTS", cnts)
                    cum_cnt = 0
                    for client in range(num_partitions):
                        parts[client] += class_members[c_class][cum_cnt:cum_cnt + cnts[client]]
                        cum_cnt += cnts[client]
            print ("PART CNTS", [len(P) for P in parts])
            #self.partitionings[spec_key] = parts, test_set

            self.partitionings[spec_key] = [[], [], None]
            for pid in tqdm(range(num_partitions)):
                #print (f"PID {pid}/{num_partitions}")
                trl, vl, tel = self._indices_to_loaders(parts[pid], test_set, val_split, (pid != 0))
                if tel is not None: self.partitionings[spec_key][2] = tel
                self.partitionings[spec_key][0].append(trl)
                self.partitionings[spec_key][1].append(vl)
            
            return self.partitionings[spec_key][0][partition_id], self.partitionings[spec_key][1][partition_id], self.partitionings[spec_key][2]
                
        #return self._indices_to_loaders(parts[partition_id], test_set, val_split)

    def get_iid_equal_partition(self, partition_id, num_partitions, test_split: Optional[float] = None, val_split: float = 0.1):
        if test_split is None and self.predefined_test_set is None:
            raise ValueError("Must either pre-define a test set, or provide a test split")
        
        spec_key = ("EQUAL", num_partitions, test_split)
        if spec_key in self.partitionings:
            parts, test_set = self.partitionings[spec_key]
        else:
            test_set, in_test = (self.predefined_test_set, self.in_predefined_test) if test_split is None else self._get_test_indices(test_split)
            
            partition_size = (self.N - len(test_set)) // num_partitions
            idxs = list(range(self.N))
            random.seed(self.random_seed)
            random.shuffle(idxs)

            parts = []
            c_idx = 0
            for p in range(num_partitions):
                c_cnt = 0
                parts.append([])
                while c_cnt < partition_size:
                    assert c_idx < self.N, "This should never fail!"
                    if not in_test[idxs[c_idx]]:
                        parts[-1].append(idxs[c_idx])
                        c_cnt += 1
                    c_idx += 1
            self.partitionings[spec_key] = parts, test_set

        return self._indices_to_loaders(parts[partition_id], test_set, val_split)
        
    def get_iid_linear_partition(self, partition_id, num_partitions, test_split: Optional[float] = None, val_split: float = 0.1, min_samples: int = 1):
        if test_split is None and self.predefined_test_set is None:
            raise ValueError("Must either pre-define a test set, or provide a test split")
        
        spec_key = ("LINEAR", num_partitions, test_split, min_samples) 
        if spec_key in self.partitionings:
            parts, test_set = self.partitionings[spec_key]
        else:
            test_set, in_test = (self.predefined_test_set, self.in_predefined_test) if test_split is None else self._get_test_indices(test_split)
            N_train = self.N - len(test_set)
            N_excess = N_train - min_samples * num_partitions
            total_shares = (num_partitions * (num_partitions - 1)) // 2
            per_share = N_excess // total_shares

            idxs = list(range(self.N))
            random.seed(self.random_seed)
            random.shuffle(idxs)

            parts = []
            c_idx = 0
            for p in range(num_partitions):
                c_cnt = 0
                partition_size = min_samples + p * per_share
                parts.append([])
                while c_cnt < partition_size:
                    assert c_idx < self.N, "This should never fail!"
                    if not in_test[idxs[c_idx]]:
                        parts[-1].append(idxs[c_idx])
                        c_cnt += 1
                    c_idx += 1
            self.partitionings[spec_key] = parts, test_set
                
        return self._indices_to_loaders(parts[partition_id], test_set, val_split)

    def get_iid_ragged_partition(self, partition_id, num_partitions, test_split: Optional[float] = None, val_split: float = 0.1):
        if test_split is None and self.predefined_test_set is None:
            raise ValueError("Must either pre-define a test set, or provide a test split")
        
        spec_key = ("RAGGED", num_partitions, test_split) 
        if spec_key in self.partitionings:
            parts, test_set = self.partitionings[spec_key]
        else:
            test_set, in_test = (self.predefined_test_set, self.in_predefined_test) if test_split is None else self._get_test_indices(test_split)
            parts = [[] for _ in range(num_partitions)]
            
            random.seed(self.random_seed)
            for i in range(self.N):
                if in_test[i]: continue
                parts[random.randint(0, num_partitions - 1)].append(i)
            self.partitionings[spec_key] = parts, test_set

        return self._indices_to_loaders(parts[partition_id], test_set, val_split)
        

from tqdm import tqdm
import os
import pickle
import numpy as np

import string
punctuation_set = set(list(string.punctuation))
def split_word(w):
    ret = []
    curr = ""
    for c in w:
        if c in punctuation_set:
            if curr != "": ret.append(curr)
            curr = ""
        curr += c
    if curr != "": ret.append(curr)
    return ret


def split_line(line, vocab_set):
    words = line.lower().split(' ')
    R = []
    for word in words:
        if word in vocab_set:
            R.append(word)
            continue
        word = word.replace("'t", "t")
        word = word.replace("'re", "re")

        
        if word in vocab_set:
            R.append(word)
            continue

        results = split_word(word)
        for res in results:
            if res in vocab_set: R.append(res)
            else:
                if res[0] in punctuation_set:
                    if res[0] in vocab_set: R.append(res[0])
                    else: R.append("UNK")
                    if res[1:] in vocab_set: R.append(res[1:])
                    else: R.append("UNK")
    return R

def encode_line(line, vocab_dict):
    toks = split_line(line, vocab_dict)
    res = np.zeros((len(toks), 100))
    for i,tok in enumerate(toks):
        if tok != "UNK":
            res[i] = vocab_dict[tok]
    return res

import os
def load_leaf_dataset(dataset: str, random_seed: int = 1337) -> Tuple[StandardDataLoader, StandardDataLoader, StandardDataLoader]:
    
    play_cnt = None
    if dataset == "shakespeare-16":
        dataset = "shakespeare"
        play_cnt = 16
    
    match dataset:
        case "femnist":
            
            with open("data/femnist/data_obj", "rb") as f:
                data = pickle.load(f)
            
            return PartitionedDataset(data, ds_name="femnist", random_seed=random_seed)
        case "cxr8":
            data = {
                'x' : [],
                'y' : [],
                'y_' : [],
                'gender' : [],
                'age': [],
                'identity': []
            }
            fnames = sorted(os.listdir("data/cxr8"))
            for fname in fnames:
                with open(f"data/cxr8/{fname}", 'rb') as f:
                    point = pickle.load(f)
                data['x'].append(1)
                data['y'].append(point['y'])
                data['y_'].append(point['y_'])
                data['age'].append(point['Patient Age'])
                data['gender'].append(point['Patient Gender'])
                data['identity'].append(point['Patient ID'])

            return PartitionedDataset(data, ds_name="cxr8", random_seed=random_seed)
            
        case "shakespeare":
            with open("data/shakespeare/all_data.json", "r") as f:
                big_obj = json.load(f)
                
            data = { 
                'x' : [],
                'y' : [],
                'person': [], 'play': []
            }
            N_plays = len(big_obj['hierarchies'])
            client_partitions = [ [] for _ in range(N_plays)]

            user_to_idx = {}
            for i,user in enumerate(big_obj["users"]): user_to_idx[user] = i
            play_list = sorted(list(set(big_obj["hierarchies"])))
            play_to_idx = {}
            for i,play in enumerate(play_list): play_to_idx[play] = i

            for user_idx,(user,play) in enumerate(tqdm(zip(big_obj["users"], big_obj['hierarchies']))):
                client_idx = play_to_idx[play]
                if play_cnt is not None and client_idx > play_cnt: continue
                u_dat = big_obj["user_data"][user]

                #start_len = len(data['x'])
                for i in range(len(u_dat['x'])):
                    client_partitions[client_idx].append(len(data['x']))
                    data['x'].append(np.array([ord(c) for c in u_dat['x'][i]]))
                    data['y'].append(ord(u_dat['y'][i]))
                    data['person'].append(user_idx)
                    data['play'].append(play_to_idx[play])
            
            client_partitions = [ p for p in client_partitions if len(p) > 0 ]
            test_set = client_partitions[-1]
            client_partitions = client_partitions[:-1]

            return PartitionedDataset(data, test_set, client_partitions, ds_name=("shakespeare" if play_cnt is None else f"shakespeare-{play_cnt}"), random_seed=random_seed)
        case _: 
            pass
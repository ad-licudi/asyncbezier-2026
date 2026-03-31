
from abc import abstractmethod

from flwr.server.client_manager import ClientManager, SimpleClientManager

class AsyncClientManager(ClientManager):
    """Abstract base class for managing Flower clients."""

    @abstractmethod
    def num_rounds(self, client_id: str) -> int:
        """Return the number of rounds the client has participated in

        Returns
        -------
        num_rounds : int
            The number of rounds.
        """

    @abstractmethod
    def add_round(self, client_id: str) -> None:
        """Return the number of rounds the client has participated in

        Returns
        -------
        num_rounds : int
            The number of rounds.
        """

class SimpleAsyncClientManager(AsyncClientManager, SimpleClientManager):

    def __init__(self) -> None:
        super().__init__()
        self.client_counts: dict[str, int] = {}

    def add_round(self, client_id: str) -> None:
        if client_id in self.client_counts:
            self.client_counts[client_id] += 1
        else:
            self.client_counts[client_id] = 1
    
    def num_rounds(self, client_id: str) -> int:
        if client_id not in self.client_counts:
            return 0
        return self.client_counts[client_id]
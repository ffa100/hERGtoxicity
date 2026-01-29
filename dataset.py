from torch_geometric.data import Dataset
from graph_utils import smiles_to_graph

class MoleculeDataset(Dataset):
    def __init__(self, df):
        super().__init__()
        self.data_list = []
        for _, row in df.iterrows():
            g = smiles_to_graph(row['Drug'], row['Y'])
            if g is not None:
                self.data_list.append(g)

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]

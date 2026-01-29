import torch
from torch_geometric.data import Data
from rdkit import Chem

def smiles_to_graph(smiles, label):
    """
    تبدیل SMILES به Graph برای PyTorch Geometric
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = [[
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        int(atom.GetHybridization())
    ] for atom in mol.GetAtoms()]

    edge_index = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index += [[i, j], [j, i]]

    return Data(
        x=torch.tensor(x, dtype=torch.float),
        edge_index=torch.tensor(edge_index).t().contiguous(),
        y=torch.tensor([label], dtype=torch.float)
    )

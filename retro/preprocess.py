from rdkit import Chem
from tqdm import tqdm
from joblib import Parallel, delayed

FRAGMENTS = open("/home/luotian/data/HelixSyn/data/1018_fragments", "r").read().splitlines()

def _filter(smi):
    mol = Chem.MolFromSmiles(smi)
    if "C+" in smi or "C-" in smi: return False
    for a in mol.GetAtoms():
        if a.GetSymbol() not in ["C", "N", "O", "F", "S", "Cl", "Br", "I", "At"]:
            return False
    l = [a.GetSymbol() for a in mol.GetAtoms()]
    if l.count("C") < 2 or l.count("C")<len(l)/2-1: return False
    for a in mol.GetAtoms():
        a.SetIsotope(0)
    smi = Chem.MolToSmiles(mol)
    return smi

FRAGMENTS = Parallel(n_jobs=64, backend="multiprocessing")(delayed(_filter)(smi) for smi in tqdm(FRAGMENTS))
FRAGMENTS = [x for x in FRAGMENTS if x]

with open("/home/luotian/data/HelixSyn/data/1018_rep_fragments", "w") as f:
    f.writelines([x+"\n" for x in FRAGMENTS])

print(len(FRAGMENTS))

extension_smis = []


def safe_canonicalize(smi: str):
    try:
        mol = Chem.MolFromSmiles(smi)
        cano_smi = Chem.MolToSmiles(mol)
        if cano_smi==None or cano_smi=="":
            return None
        return cano_smi
    except:
        return None

def nth_replace(s, old, new, n=1):
   left_join = old
   right_join = old
   groups = s.split(old)
   nth_split = [left_join.join(groups[:n]), right_join.join(groups[n:])]
   return new.join(nth_split)

# print(nth_replace("121221", "1", "3", 1))

def to_only_one_at(smi):
    n1 = smi.count("[At]")
    plain_smi = smi.replace("[At]", "[H]")
    res = []
    for i in range(n1):
        _smi = safe_canonicalize(nth_replace(plain_smi, "[H]", "[At]", i+1))
        if _smi != None:
            res.append(_smi)
    return set(res)

res_list = Parallel(n_jobs=64, backend="multiprocessing")(delayed(to_only_one_at)(smi) for smi in tqdm(FRAGMENTS))


res = list(set([x for l in res_list for x in l]))

print(len(res))






def is_ext_smi(smi):
    assert "At" in smi
    mol = Chem.MolFromSmiles(smi.replace("([At])", "([H])").replace("[At]", "[H]"))
    ri = list(mol.GetRingInfo().AtomRings())
    if ri:
        if mol.GetNumAtoms()<=10: return True
        else: return False
    else:
        if mol.GetNumAtoms()<=6: return True
        else: return False

flags = Parallel(n_jobs=64, backend="multiprocessing")(delayed(is_ext_smi)(smi) for smi in tqdm(res))

print(flags.count(True))

with open("/home/luotian/data/HelixSyn/data/1018_ext_fragments", "w") as f:
    f.writelines([x+"\n" for f, x in zip(flags, res) if f])
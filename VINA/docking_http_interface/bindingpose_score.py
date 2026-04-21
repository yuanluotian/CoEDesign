import numpy as np
import MolKit
import MolKit.molecule
import MolKit.pdbWriter
import os
from MolKit.hydrogenBondBuilder import getHBAtoms
from MolKit.interactionDescriptor import InteractionDescriptor


def distance(x, y):
    return np.sqrt(np.sum(np.square(np.array(x) - np.array(y))))

def get_DonorAcceptor(lig):
    donorsp2Ats, donorsp3Ats, acceptorsp2Ats, acceptorsp3Ats = getHBAtoms(lig)
    donor = donorsp2Ats.union(donorsp3Ats)
    acceptor = acceptorsp2Ats.union(acceptorsp3Ats)
    return donor, acceptor

def alldis_to_point(point, atomset):
    p = np.array(point)
    atom_coords = np.array(atomset.coords)
    all_dis = np.sqrt(np.sum(np.square(atom_coords - p), 1))
    return all_dis

def residue_set_center(rs):
    atomset = MolKit.molecule.AtomSet()
    for r in rs:
        atomset.extend(r.getAtoms())
    all_coords = np.array(atomset.coords)
    return all_coords.mean(0)


writer = MolKit.pdbWriter.PdbqtWriter()
protein_path = "/workspace/Molecular_generation/mol_opt_torch/mol_evolution/AIXB/7rc9_pure_prepare.pdb"


# protein_path = '/workspace/Molecular_generation/mol_opt_torch/mol_evolution/5p9k/DN_1_pocket_user_defined_docked.pdbqt'

protein_pdbqt = MolKit.Read(protein_path)


# GLY351 = protein_pdbqt[0].chains[1].residues.get("GLY351")[0]



# GLY351_N = GLY351.get("N")[0]



# import pdb
# pdb.set_trace()
# Met477_Hs = Met477.get("H")
# Lys430_Hs = Met477.get("H")
def sevenrc9_select(case_dir):
    # print(pdbqt_path)
    # flag = False
    # ligand_pdbqt = MolKit.Read(pdbqt_path)
    # for i, lig in enumerate(ligand_pdbqt):
    #     if i >= 1:
    #         break
    # import pdb
    # pdb.set_trace()
    cmd = '/opt/conda/envs/py36/bin/obabel -ipdbqt %s -opdb -O %s' % (os.path.join(case_dir, "pocket_user_defined_docking1.pdbqt"), os.path.join(case_dir, "pocket_user_defined_docking1.pdb"))
    os.system(cmd)
    ligand_pdbqt = MolKit.Read(os.path.join(case_dir, "pocket_user_defined_docking1.pdbqt"))
    ligand_pdb = MolKit.Read(os.path.join(case_dir, "pocket_user_defined_docking1.pdb"))


    # ligand_pdbqt = MolKit.Read(case_dir)

    out_path = os.path.join(case_dir, "pose_score.txt")
    # ligand_pdbqt = MolKit.Read(pdbqt_path)
    interaction = InteractionDescriptor(ligand_pdb, protein_pdbqt, detect_pi=True)
    pipi_tyr567 = False
    pipi_phe405 = False
    pipi_tyr348 = False
    pipi_phe494 = False
    hbd_gly351 = False
    pipi_phe495 = False
    hbd_phe494 = False
    hbd_gly351_close = False

    if interaction.results['macro_hb_gly_res']:
        if 'GLY351' in interaction.results['macro_hb_gly_res'].__str__():
            hbd_gly351 = True

    if interaction.results['macro_close_non_hb']:
        if '351' in interaction.results['macro_close_non_hb'].__str__():
            hbd_gly351_close = True


    if interaction.results['macro_hbas']:
        if '494' in interaction.results['hbas_macro'].__str__():
            hbd_phe494 = True

    if interaction.results['pi_pi']:
        pipi_protein = interaction.results['pi_pi'][0][1]
        if '567' in pipi_protein.__str__():
            pipi_tyr567 = True
        if '405' in pipi_protein.__str__():
            pipi_phe405 = True
        if '348' in pipi_protein.__str__():
            pipi_tyr348 = True
        if '494' in pipi_protein.__str__():
            pipi_phe494 = True
        if '495' in pipi_protein.__str__():
            pipi_phe495 = True
    sums =  sum([pipi_tyr567, pipi_phe405, pipi_tyr348, pipi_phe494, hbd_gly351 * 3, pipi_phe495, hbd_phe494, hbd_gly351_close])
    print(pipi_tyr567, pipi_phe405, pipi_tyr348, pipi_phe494, hbd_gly351, pipi_phe495, hbd_phe494, hbd_gly351_close)
    with open(out_path, 'w') as f:
        f.write(str(sums))



if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--docked_dir', required=True)  
    args = parser.parse_args()
    sevenrc9_select(args.docked_dir)
  
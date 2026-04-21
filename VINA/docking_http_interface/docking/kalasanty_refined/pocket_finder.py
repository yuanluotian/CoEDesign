import os
import json
import gzip
import pybel
from misc.ligand_extract import PocketFromLigandDetector
# from .pocket_predictor import PocketPredictor
from utils import wget
import logging
import numpy as np

class PdbSiteDownloader:

    def get_pdbsite(self, pdbid, out_dir):
        dirid = pdbid[1:3]
        full_name = "pdb{}.ent.gz".format(pdbid)
        local_path = os.path.join(out_dir, full_name)
        download_url = "http://ftp.rcsb.org/pub/pdb/data/structures/divided/pdb/{}/pdb{}.ent.gz".format(dirid, pdbid)
        try:
            wget.download(download_url, local_path, bar=None)
        except Exception as e:
            logging.error(str(e))
            return {"flag": False}

        with gzip.open(local_path, 'rb') as fr:
            gzip_filename = os.path.join(out_dir, "{}.pdb".format(pdbid))
            with open(gzip_filename, "w") as fw:
                fw.write(fr.read().decode("utf-8"))
        return {"flag": True, "filepath": gzip_filename}


class PocketFinder:

    def __init__(self, predictor=None, detector=None):
        if predictor is None:
            self.predictor = PocketPredictor()
        else:
            self.predictor = predictor

        if detector is None:
            self.detector = PocketFromLigandDetector(include_het_resname=False, 
                                                     save_clean_structure=True,
                                                     keep_other_hets=False,
                                                     min_lig_atoms=3)
        else:
            self.detector = detector

        self.pdbsite_downloader = PdbSiteDownloader()

    def find_all_pockets(self, in_protein_file, out_dir, pdbid=None, protein_name=None):
        if out_dir:
            if not os.path.exists(out_dir):
                os.makedirs(out_dir)

        if pdbid is None:
            pdbid = self.parse_pdbid(in_protein_file)
            logging.info("parsed pdbid from protein_file: {}".format(pdbid))

        if pdbid is None:
            m_index_predicted = self.predict_new_pockets(in_protein_file, out_dir)
            m_index_detected = self.detect_existed_pockets(in_protein_file, out_dir)
        else:
            logging.info("...... try to download protein-ligand-complex ......")
            ret = self.pdbsite_downloader.get_pdbsite(pdbid, out_dir)
            if not ret['flag']:
                # could not find corresponding protein-ligand-complex from DB
                m_index_predicted = self.predict_new_pockets(in_protein_file, out_dir)
                m_index_detected = self.detect_existed_pockets(in_protein_file, out_dir)
            else:
                m_index_detected = self.detect_existed_pockets(ret['filepath'], out_dir, protein_name)
                m_index_predicted = self.predict_new_pockets(in_protein_file, out_dir)

        # merge predicted pockets and detected pockets
        m_index = {"pockets": [], "centers": []}
        m_index["pockets"].extend(m_index_detected["pockets"])
        m_index["centers"].extend(m_index_detected["centers"])
        m_index_predicted_filtered = self.filter_predicted_pockets_by_overlap(
                                           m_index_detected["pockets"],
                                           m_index_predicted["pockets"],
                                           threshold=0.5)
        m_index["pockets"].extend(m_index_predicted_filtered["pockets"])
        m_index["centers"].extend(m_index_predicted_filtered["centers"])

        with open(os.path.join(out_dir, "index.json"), "w") as fw:
            json.dump(m_index, fw)
        return m_index

    def detect_existed_pockets(self, in_protein_file, out_dir, protein_name=None):
        ret = {"pockets": [], "centers": []}
        try:
            ret = self.detector.run_one(in_protein_file, out_dir, protein_name)
        except Exception as e:
            logging.error(str(e))
        return ret

    def predict_new_pockets(self, in_protein_file, out_dir):
        return self.predictor.predict(in_protein_file, out_dir)

    def parse_pdbid(self, in_protein_file):
        ''' parse pdbid from protein_file '''
        pdbid = None
        with open(in_protein_file) as fr:
            line = fr.readline()
            if line.startswith("HEADER"):
                tokens = line.split()
                if len(tokens) != 0:
                    if len(tokens[-1]) == 4:
                        pdbid = tokens[-1].lower()
        return pdbid

    def overlap_ratio(self, pocket1, pocket2):
        ''' calculate the overlap ratio of two pockets 
        @params pocket1: pocket1 filepath
        @params pocket2: pocket2 filepath
        '''
        mol1 = next(pybel.readfile(pocket1.split(".")[-1], pocket1))
        mol2 = next(pybel.readfile(pocket2.split(".")[-1], pocket2))
        coords1 = np.array([atom.coords for atom in mol1.atoms])
        mol1_cube = [np.min(coords1, axis=0), np.max(coords1, axis=0)]
        coords2 = np.array([atom.coords for atom in mol2.atoms])
        mol2_cube = [np.min(coords2, axis=0), np.max(coords2, axis=0)]
        return self.overlap_ratio_of_cubes(mol1_cube, mol2_cube)

    def overlap_ratio_of_cubes(self, cube1, cube2):
        ''' calculate the overlap ratio of two cubes 
        @params cube1: np.array([[x_min, y_min, z_min], [x_max, y_max, z_max]])
        @params cube2: np.array([[x_min, y_min, z_min], [x_max, y_max, z_max]])
        '''
        cube1_vol = (cube1[1][0] - cube1[0][0]) * (cube1[1][1] - cube1[0][1]) * (cube1[1][2] - cube1[0][2])
        cube2_vol = (cube2[1][0] - cube2[0][0]) * (cube2[1][1] - cube2[0][1]) * (cube2[1][2] - cube2[0][2])
        inter_cube = [np.max([cube1[0], cube2[0]], axis=0), 
                      np.min([cube1[1], cube2[1]], axis=0)]
        if (inter_cube[1] - inter_cube[0] < 0).any():
            return 0.0
        else:
            inter_vol = (inter_cube[1][0] - inter_cube[0][0]) * (inter_cube[1][1] - inter_cube[0][1]) * (inter_cube[1][2] - inter_cube[0][2])
            return inter_vol / (cube1_vol + cube2_vol - inter_vol)

    def filter_predicted_pockets_by_overlap(self, ref_pockets, candi_pockets, threshold=0.5):
        ''' discard the `candi_pocket` whose overlap_ratio with some `ref_pocket` is greater than `threshold`
        @params ref_pockets:
        @params candi_pockets:
        @params threshold:
        '''
        ref_cubes = []
        for ref_pocket in ref_pockets:
            logging.info("ref_pocket: {}".format(ref_pocket))
            ref_mol = next(pybel.readfile(ref_pocket.split(".")[-1], ref_pocket))
            ref_coord = np.array([atom.coords for atom in ref_mol.atoms])
            ref_cubes.append([np.min(ref_coord, axis=0), np.max(ref_coord, axis=0)])
        
        ret_pockets = {"pockets": [], "centers": []}
        for candi_pocket in candi_pockets:
            candi_mol = next(pybel.readfile(candi_pocket.split(".")[-1], candi_pocket))
            candi_coord = np.array([atom.coords for atom in candi_mol.atoms])
            candi_cube = [np.min(candi_coord, axis=0), np.max(candi_coord, axis=0)]
            
            if (len(ref_cubes) > 0) and \
               (np.max([self.overlap_ratio_of_cubes(candi_cube, ref_cube) for ref_cube in ref_cubes]) > threshold):
                # overlap_ratio with some `ref_pocket` is greater than `threshold`
                logging.info("{} overlap_ratio is greater than the threshold, so it will be discarded".format(candi_pocket))
            else:
                ref_cubes.append(candi_cube)
                ret_pockets["pockets"].append(candi_pocket)
                ret_pockets["centers"].append(np.around(np.mean(candi_coord, axis=0), decimals=3).tolist())
        return ret_pockets


if __name__ == '__main__':
    # predictor is Not used
    out_dir = './td_save'
    pdbid = '100d'

    in_protein_file = out_dir + '/100d.pdb'
    p = PocketFinder(predictor=11,detector=None)
    p.find_all_pockets(in_protein_file=in_protein_file,out_dir=out_dir)


    # g = PdbSiteDownloader()
    # g.get_pdbsite(out_dir=out_dir,pdbid=pdbid)
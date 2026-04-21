import os
import json
import gzip
from .misc.ligand_extract import PocketFromLigandDetector
from .utils import wget
import logging


class PdbSiteDownloader:

    def get_pdbsite(self, pdbid, out_dir):
        dirid = pdbid[1:3]

        # for online
        # full_name = "pdb{}.ent.gz".format(pdbid)
        # local_path = os.path.join(out_dir, full_name)
        download_url = "http://ftp.rcsb.org/pub/pdb/data/structures/divided/pdb/{}/pdb{}.ent.gz".format(dirid, pdbid)

        # for offline
        full_name = "{}.pdb.gz".format(pdbid)
        local_path = os.path.join(out_dir, full_name)

        if not os.path.exists(local_path):
            try:
                wget.download(download_url, local_path, bar=None)
            except Exception as e:
                logging.error(str(e))
                return {"flag": False}
        else:
            print(f'The protein {pdbid} exists.')

        with gzip.open(local_path, 'rb') as fr:
            gzip_filename = os.path.join(out_dir, "{}.pdb".format(pdbid))
            with open(gzip_filename, "w") as fw:
                fw.write(fr.read().decode("utf-8"))
        return {"flag": True, "filepath": gzip_filename}


class PdbClean:
    def __init__(self, detector=None):

        if detector is None:
            self.detector = PocketFromLigandDetector(include_het_resname=False,
                                                     save_clean_structure=True,
                                                     keep_other_hets=False,
                                                     min_lig_atoms=3)
        else:
            self.detector = detector

        self.pdbsite_downloader = PdbSiteDownloader()

    def get_clean_protein(self, out_dir, pdbid=None, protein_name=None):
        if out_dir:
            if not os.path.exists(out_dir):
                os.makedirs(out_dir)

        logging.info("...... try to download protein-ligand-complex ......")
        ret = self.pdbsite_downloader.get_pdbsite(pdbid, out_dir)
        if not ret['flag']:
            raise ValueError('Could not find corresponding protein-ligand-complex from DB')
        else:
            m_index_detected = self.detect_existed_pockets(ret['filepath'], out_dir, protein_name)

        # merge predicted pockets and detected pockets
        m_index = {"pockets": [], "centers": []}
        m_index["pockets"].extend(m_index_detected["pockets"])
        m_index["centers"].extend(m_index_detected["centers"])

        # with open(os.path.join(out_dir, "index.json"), "w") as fw:
        #     json.dump(m_index, fw)

        return m_index

    def detect_existed_pockets(self, in_protein_file, out_dir, protein_name=None):
        ret = {"pockets": [], "centers": []}
        try:
            ret = self.detector.run_one(in_protein_file, out_dir, protein_name)
        except Exception as e:
            logging.error(str(e))
        return ret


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



if __name__ == '__main__':
    p = PdbClean()
    p.get_clean_protein(out_dir='./test',pdbid='1e66')


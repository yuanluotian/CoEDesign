import os
import torch

from unicore.utils import import_user_module
from unicore import checkpoint_utils
from unicore import tasks
from unicore.logging import progress_bar
from unicore import utils

class ARGs:
	def __init__(self):
		self.seed = 0
		self.user_dir = None
		self.model_path = None
		self.task = 'docking_pose_v2'
		self.data = None
		self.finetune_mol_model = None
		self.finetune_pocket_model = None
		self.arch = "docking_pose_v2"
		self.loss = "docking_pose_v2_infer"
		self.conf_size = 1
		self.max_pocket_atoms = 256
		self.required_batch_size_multiple = 1
		self.batch_size = 240
		self.num_workers = 16
		self.data_buffer_size = 10
		self.recycling = 1
		self.dist_threshold = 8.0
		self.results_path = None
		self.activate_edit_direction = True
		self.activate_edit_site = True
		self.activate_edit_frag = True
		self.activate_rotation = False
		self.activate_translation = False
		self.activate_torsion = False
		self.finetune_pair_encoder = False

def main():
	import sys
	import argparse
	import pickle as pkl
	
	def save_pickle(data, path):
		with open(path, "wb") as f:
			pkl.dump(data, f)
			
	def load_pickle(path):
		with open(path, "rb") as f:
			data = pkl.load(f)
			return data

	parser = argparse.ArgumentParser()
	parser.add_argument("-i", "--input")
	parser.add_argument("-o", "--output")
	parser.add_argument("--unimol-dir")
	parser.add_argument("--tmp-dir")
	parser.add_argument("--model-path")
	parser.add_argument("--device", type=int)
	
	opt = parser.parse_args()
	sys.path.append(opt.unimol_dir)
	lmdb_file = opt.input
	ret_file = opt.output
	ret_dir = os.path.split(ret_file)[0]
	args = ARGs()
	args.user_dir = opt.unimol_dir
	args.model_path = opt.model_path
	args.data = opt.tmp_dir
	args.results_path = opt.tmp_dir
	import_user_module(args)
	state = checkpoint_utils.load_checkpoint_to_cpu(args.model_path)
	task = tasks.setup_task(args)
	model = task.build_model(args)
	torch.cuda.set_device(opt.device)
	model.load_state_dict(state["model"], strict=False)
	model.to(torch.device(opt.device))
	loss = task.build_loss(args)
	loss.eval()
	task.load_dataset("test", combine=False, epoch=1)
	dataset = task.dataset("test")
	assert len(dataset)<240
	itr = task.get_batch_iterator(
			dataset=dataset,
			batch_size=args.batch_size,
			ignore_invalid_inputs=True,
			required_batch_size_multiple=args.required_batch_size_multiple,
			seed=args.seed,
			num_shards=1,
			shard_id=0,
			num_workers=args.num_workers,
			data_buffer_size=args.data_buffer_size,
		).next_epoch_itr(shuffle=False)
	progress = progress_bar.progress_bar(
        itr,
        log_format="simple",
        log_interval=50,
        prefix=f"valid on tmp_test subset",
        default_log_format="tqdm",
    )
	ret0, ret1, ret2 = None, None, None
	for i, sample in enumerate(progress):
		assert i<=0
		sample = utils.move_to_cuda(sample)
		direction_logits, site_logits, frag_logits = task.valid_step(sample, model, loss, test=True)
		ret0 = direction_logits.cpu().numpy()
		ret1 = site_logits.cpu().numpy()
		ret2 = frag_logits.cpu().numpy()
	save_pickle([ret0, ret1, ret2], ret_file)
	print("save results to {}".format(ret_file))
	
	

	
	


if __name__ == "__main__":
	main()
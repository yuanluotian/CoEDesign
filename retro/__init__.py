from retro.retrosynthesis import batch_pseudo_retrosynthesis, batch_retrosynthesis
from retro.syn_route_edit import batch_pseudo_edit_syn_route


class PseudoRetroModule:
    def __init__(self, opt):
        self.num_cores = opt.num_cores

    def batch_retrosynthesis(self, mols, centers):
        return batch_pseudo_retrosynthesis(mols, centers, self.num_cores)

    def batch_edit_syn_route(self, syn_routes, sites, directions, fps):
        return batch_pseudo_edit_syn_route(syn_routes, sites, directions, fps, self.num_cores)


class RetroModule(PseudoRetroModule):
    def __init__(self, opt):
        super().__init__(opt)
        self.fmt = None
        self.tpls = open(opt.pure_tpl_path, "r").read().splitlines()

    def batch_retrosynthesis(self, mols, centers):
        return batch_retrosynthesis(
            mols, centers, self.tpls, self.num_cores, self.fmt
        )


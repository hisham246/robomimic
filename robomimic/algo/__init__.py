from robomimic.algo.algo import register_algo_factory_func, algo_name_to_factory_func, algo_factory, Algo, PolicyAlgo, ValueAlgo, PlannerAlgo, HierarchicalAlgo, RolloutPolicy

# note: these imports are needed to register these classes in the global algo registry
from robomimic.algo.bc import BC, BC_Gaussian, BC_GMM, BC_VAE, BC_RNN, BC_RNN_GMM
from robomimic.algo.bcq import BCQ, BCQ_GMM, BCQ_Distributional
from robomimic.algo.cql import CQL
from robomimic.algo.iql import IQL
from robomimic.algo.gl import GL, GL_VAE, ValuePlanner
from robomimic.algo.hbc import HBC
from robomimic.algo.iris import IRIS
from robomimic.algo.td3_bc import TD3_BC
from robomimic.algo.diffusion_policy import DiffusionPolicyUNet
from robomimic.algo.maniflow_policy import ManiFlowPolicy
from robomimic.algo.bc_cami import BC_CaMI
from robomimic.algo.bc_cami_lcp import BC_CaMI_LCP
from robomimic.algo.bc_cami_cance import BC_CaMI_CaNCE
from robomimic.algo.bc_cami_cance_action import BC_CaMI_CaNCE_Act
from robomimic.algo.maniflow_cami import ManiFlowCaMI
from robomimic.algo.maniflow_cami_v2 import ManiFlowCaMIV2
from robomimic.algo.maniflow_cami_v2 import ManiFlowCaMIV3
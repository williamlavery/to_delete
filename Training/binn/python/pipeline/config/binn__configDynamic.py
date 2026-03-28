
# [50, 100, 200] binns: trian for longer
# (2,1) (2,5), (3,1) stop at 64
#  total 10,000

x2_opts = ['0p0']
x3_opts = ['0p0']
x4_opts = [2,3] # loop
x5_opts = [1,5] # loop
hoursRanges = [range(24, 97, 4)] # just for populating inital param grid
tends = [52, 56, 64]
dxs = [100.0]
dys = [100.0]
K = 1
D_constraint_bools = [0]#[0, 1]#,1]
D_bounds = [1]
allConstraints = 0

# ======
valid_x4x5s = [(2, 5)]#, (2, 5), (3, 1)]
valid_dxdys = [(100.0, 100.0)]#[(50.0, 50.0), (100.0, 100.0)]


def valid_hoursRange_func(x4opt, x5opt, tend):
    if (x4opt, x5opt, tend) == (2, 3, 52):
        return range(8, tend+1, 4)
    elif (x4opt, x5opt, tend) == (2, 5, 56):
        return range(24, tend+1, 4)
    elif (x4opt, x5opt, tend) == (3, 1, 64):
        return range(4, tend+1, 4)
    else:
        return None



# Low level
# ============================================================
binnUsizes = [64]
binnDsizes= [4]
binnGsizes = [4]
binnModelLabels = [0]
binnESs = [501]#, 1000, 2000]
DoneParamBool=False

# split seeds
binnTVsplitSeeds = [0]#range(1)
denoiseTVsplitSeeds = [0]#range(1)

# Medium level
# ============================================================
binnVFs = [0.2]
binnEpochs = int(1e5)


twoStepBools = [0]#1
binnInitializeDenoiseBool = 1

# High level
# ============================================================
# pde loss
BCbool= 0
numPDEsamples = [100]
combineDenoise = None#[0,1,2]
binnES_check = [10000]#[2000, 3000,5000]

# data loss
BNdataLossFuncLabels = ["MSE"]



# =================== Denoise
# Medium-level
denoiseVF = 0.2
denoiseES = 500
denoiseEpochs_lst = [10000]




# High level
# ============================================================
# loss
denoiseManualTermination = None
DNdataLossFuncLabel = "MSE"




# Determined
# ============================================================
# ============================================================
#binnInitializeDenoiseBool = 1 if twoStepBool else binnInitializeDenoiseBool
if DoneParamBool and len(binnDsizes) != 1:
    raise ValueError("DoneParamBool is True, but binnDsizes contains multiple values. Only one D_size is allowed when DoneParamBool=True.")


def extend_a_with_b(a, b):
    a = np.array(a)
    b = np.array(b)
    
    missing = b[~np.isin(b, a)]  # elements in b but not in a
    if missing.size > 0:
        a = np.concatenate([a, missing])
    return a

# If using combine need to ensure there will be enough denoiseTVsplitSeeds
if combineDenoise:
    denoiseTVsplitSeeds = extend_a_with_b(denoiseTVsplitSeeds, combineDenoise)







x2_opts = ['0p0']
x3_opts = ['0p0']
x4_opts = [3]
x5_opts = [1]
hoursRanges = [range(8, 97, 4)]
dxs = [100.0]
dys = [100.0]
K = 1


# Medium-level
denoiseVFs = [0.2]
denoiseESs = [1000]
denoiseEpochs_lst = [1e3]

# Low-level
denoiseUsizes = [64]
denoiseModelLabels = [0]#,1,2]
denoiseTVsplitSeeds = [0]#,1,2]
dataGammas = [1]
dataNoiseSeeds = [0]
combineDenoise = None#[0,1,2]


# High level
# ============================================================
# loss
denoiseManualTermination = None
DNdataLossFuncLabel = "MSE"


# ==========================================
denoiseEpochs_list = denoiseEpochs_lst[:len(denoiseTVsplitSeeds)]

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


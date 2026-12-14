import earthaccess, h5py

URL = ("https://nisar.asf.earthdatacloud.nasa.gov/NISAR/NISAR_L2_GCOV_PROVISIONAL_V1/"
       "NISAR_L2_PR_GCOV_033_136_D_092_4005_DHDH_A_20261021T153804_20261021T153839_P05023_N_F_J_001/"
       "NISAR_L2_PR_GCOV_033_136_D_092_4005_DHDH_A_20261021T153804_20261021T153839_P05023_N_F_J_001.h5")

earthaccess.login()            # prompts for your Earthdata username/password the first time
f = earthaccess.open([URL])[0]

with h5py.File(f, "r") as h:
    def show(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(name, obj.shape, obj.dtype, obj.chunks)
    h.visititems(show)
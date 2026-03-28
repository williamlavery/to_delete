# ============================ Load the data in to processs  ============================

def DN_load_raw_func_info(data_obj_params):
    return data_obj_params["RDEq_params_store"]


def DN_load_raw_data(data_obj_params):

    additional_params = data_obj_params["additional_params"]
    dataObj_path = additional_params["inital_path"]
    full_path = os.path.join(dataObj_path, dictToPath(RDEq_params_store))

    func_info = DN_load_raw_func_info(data_obj_params=data_obj_params)
    info_path = dictToPath(func_info)

    load_path = os.path.join(os.path.join(dataObj_path, info_path,"data_obj.npy"))
    data_obj = np.load(load_path, allow_pickle=True).item(0)

    return func_info, data_obj





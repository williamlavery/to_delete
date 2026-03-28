
def DATA_data_construct(data_obj_params):
    
    RDEq_params_store = data_obj_params["RDEq_params_store"]
    additional_params = data_obj_params["additional_params"]

    x2_opt = RDEq_params_store["x2opt"]
    x3_opt = RDEq_params_store["x3opt"]
    x4_opt = RDEq_params_store["x4opt"]
    x5_opt = RDEq_params_store["x5opt"]
    x7 = RDEq_params_store["x7"]
    dx = RDEq_params_store["dx"]
    dy = RDEq_params_store["dy"]
    xmax = RDEq_params_store["xmax"]
    ymax = RDEq_params_store["ymax"]
    xmin = RDEq_params_store["xmin"]
    ymin = RDEq_params_store["ymin"]
    hoursRange = RDEq_params_store["hoursRange"]
    gamma  = RDEq_params_store["gamma"]
    data_root = additional_params["data_root"]


    data_obj = Data_experiment(x2_opt= x2_opt,
                    x3_opt= x3_opt,
                    x4_opt= x4_opt,
                    x5_opt= x5_opt,
                    x7= x7,
                    hoursRange= hoursRange,
                    dx= dx,
                    dy= dy,
                    xmax= xmax,
                    ymax= ymax,
                    xmin= xmin,
                    ymin= ymin,
                    gamma= gamma,
                    data_root= data_root)

    return data_obj
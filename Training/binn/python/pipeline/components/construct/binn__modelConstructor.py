# DONE


def BN_model_construction_func_info(model_params):
    return unravel_one_level(binn_model_params)


def BN_model_construction(data_obj_orig, 
                         data_obj_params, 
                        model_params):
    

    binn_model_params = model_params["binn_model_params"]
    binn_construction_params = binn_model_params["binn_construction_params"]
    binnUsize = binn_construction_params["binnUsize"]
    binnDsize = binn_construction_params["binnDsize"]
    D_one_param_bool = binn_construction_params["DoneParamBool"]
    binnGsize = binn_construction_params["binnGsize"]
    device =  binn_construction_params["binnDevice"]

    data_obj_params["additional_params"]["x1"] = data_obj_orig.x1
    data_obj_params["additional_params"]["x2"] = data_obj_orig.x2
    data_obj_params["additional_params"]["u_red_max"] = data_obj_orig.u_red_max
    data_obj_params["additional_params"]["u_green_max"] = data_obj_orig.u_green_max


    _, data_loss_func = BN_model_data_loss_func(model_params=model_params)                               
    _, pde_loss_func = BN_model_pde_loss_func(model_params=model_params)    


    NN_binn = BINN_2d(data_obj_params=data_obj_params, 
                   model_params=model_params,
                   data_loss_func=data_loss_func,
                   pde_loss_func=pde_loss_func)

    func_info = BN_model_construction_func_info(model_params=model_params)

    return  func_info, NN_binn


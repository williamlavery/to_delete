

def DATA_finder(data_obj_params):

    RDEq_params_store = data_obj_params["RDEq_params_store"]


    additional_params = data_obj_params["additional_params"]
    data_obj_path = additional_params["inital_path"]
    full_path = os.path.join(data_obj_path, dictToPath(RDEq_params_store))

    if os.path.exists(full_path) and os.listdir(full_path):
        #print(f"⚠️  Data directory already exists and is non-empty: {full_path}")
        return full_path, 1
    else:
        #print(f"✅ Data will be saved to: {full_path}")
        os.makedirs(full_path, exist_ok=True)
        return full_path, 0



def DATA_sim(data_obj_params):

    data_path_dir, file_present = DATA_finder(data_obj_params)
    data_path_file = os.path.join(data_path_dir,"data_obj.npy")


    additional_params = data_obj_params["additional_params"]
    
    if file_present and not additional_params["overwrite_bool"]:
        print("No new data generated")
    
    else:
        
        # ========================== save data ==================
        data_obj= DATA_data_construct(data_obj_params=data_obj_params)

        os.makedirs(data_path_dir, exist_ok=True)
        np.save(data_path_file, arr = data_obj, allow_pickle=True)  # save structure
        #print("Saved file as:",data_path_file)

    if additional_params["plot_bool"]:
        data_obj = np.load(data_path_file, allow_pickle=True).item()
        plot_experiment_panels_single_figure(exp=data_obj)





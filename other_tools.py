import pandas as pd


def get_model_information(model, txt_file) :
    
    print()
    print("Model summary")
    txt_file.write("\nModel summary\n")

    model_parameters = [layer for layer in model.parameters()]
    layer_name = [child for child in model.children()]

    comlumn_name = ["Layer Name",
                    "Number of trainable parameters",
                    "Number of non trainable parameters"]
    table_information = pd.DataFrame(columns=comlumn_name)

    character_counts = [len(str(string_element)) for string_element in layer_name]
    max_character_number = max(character_counts)
    
    egals = "=" * (max_character_number + 2 + 30 + 2 + 36)
    print(egals)
    txt_file.write(f"\n{egals}\n")

    j = 0
    total_trainable_params = 0
    total_params = 0

    for i in layer_name :
        tmp_list = []

        try :
            bias = (i.bias is not None)

            if bias is True :
                if model_parameters[j].requires_grad is True :
                    trainable_params = model_parameters[j].numel() + model_parameters[j+1].numel()
                    tmp_list.append(str(i))
                    tmp_list.append(trainable_params)
                    tmp_list.append(0)

                    total_trainable_params += trainable_params

                else :
                    params = model_parameters[j].numel() + model_parameters[j+1].numel()
                    tmp_list.append(str(i))
                    tmp_list.append(0)
                    tmp_list.append(params)

                    total_params += params

                j = j+2

            else :
                if model_parameters[j].requires_grad is True :
                    trainable_params = model_parameters[j].numel()
                    tmp_list.append(str(i))
                    tmp_list.append(trainable_params)
                    tmp_list.append(0)
                    total_trainable_params += trainable_params
                
                else :
                    params = model_parameters[j].numel()
                    tmp_list.append(str(i))
                    tmp_list.append(0)
                    tmp_list.append(params)
                    total_params += params

                j = j+1

        except :

            tmp_list.append(str(i))
            tmp_list.append(0)
            tmp_list.append(0)
            
        table_information.loc[len(table_information)] = tmp_list

    print(table_information.to_string(index=False, justify="center"))
    print("=" * (max_character_number + 2 + 30 + 2 + 36))
    print(f"Total")
    print(f" Trainable Parameters: {total_trainable_params}")
    print(f" Non Trainable Parameters: {total_params}")
    print("=" * (max_character_number + 2 + 30 + 2 + 36))
    print()

    txt_file.write("\n")
    txt_file.write(table_information.to_string(index=False, justify="center"))
    txt_file.write("\n")
    txt_file.write(egals)
    txt_file.write("\n")
    txt_file.write("Total")
    txt_file.write(f"\nTrainable Parameters: {total_trainable_params}\n")
    txt_file.write(f"\nNon Trainable Parameters: {total_params}\n")
    txt_file.write(f"\n{egals}\n")

import torch
import torch.nn as nn
from tqdm import tqdm
import pandas as pd
import numpy as np
from metrics_tools import model_performances, plot_score_graphs

def compute_accuracy(labels, outputs) :

    labels = labels.argmax(dim=1)
    outputs = outputs.argmax(dim=1)

    corrects = (outputs==labels)
    accuracy = corrects.sum().float()/float(labels.size(0))

    return accuracy.item()


def train_model(epoch_number, train_loader, 
                validation_loader, model, 
                optimizer, scheduler, loss_function, device, results_path, my_folder_name) :

    training_epoch_scores = pd.DataFrame(columns=["Loss", "Accuracy",
                                                  "Balanced Accuracy", "F1-score","Kappa", 
                                                  "Top 2 Accuracy",
                                                  "Top 3 Accuracy"])
    
    validation_epoch_scores = pd.DataFrame(columns=["Loss", "Accuracy",
                                                    "Balanced Accuracy", "F1-score","Kappa", 
                                                    "Top 2 Accuracy",
                                                    "Top 3 Accuracy"])
    patience = 10
    count = 0
    best_accuracy = 0
    
    for epoch in range(epoch_number) :

        model.train()

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        mini_batch_counter = 0

        running_loss = 0.0
        running_accuracy = 0.0

        all_outputs = []
        all_labels = []

        with tqdm(train_loader, unit="mini_batch") as progress_epoch :

            for inputs, labels in progress_epoch :

                progress_epoch.set_description(f"Epoch {epoch+1}/{epoch_number}")

                inputs, labels = inputs.to(device), labels.to(device)

                all_labels, all_outputs, loss, accuracy = compute_model_outputs(inputs, labels, device, model,
                                                                                all_labels, all_outputs, loss_function)
                

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()
                running_accuracy += accuracy
                
                progress_epoch.set_postfix(train_loss=running_loss / (mini_batch_counter + 1),
                                           train_accuracy=100.*(running_accuracy / (mini_batch_counter + 1)))

                mini_batch_counter += 1
       
        training_epoch_scores = model_performances(np.array(all_labels), np.array(all_outputs),
                                                   running_loss / mini_batch_counter, training_epoch_scores)
        
       
        validation_epoch_scores = validate_model(validation_loader, model, 
                                                 loss_function, device, validation_epoch_scores)

        #if validation_epoch_scores["Accuracy"].iloc[-1] > best_accuracy:
        #    best_accuracy = validation_epoch_scores["Accuracy"].iloc[-1]
        #else:
        #    count += 1
#
        #if count == patience:
        #    print("early stopping")
        #    plot_score_graphs(training_epoch_scores, validation_epoch_scores, results_path, my_folder_name)
        #    
        #    return model
        
    plot_score_graphs(training_epoch_scores, validation_epoch_scores, results_path, my_folder_name)
    
    return model


def compute_model_outputs(inputs, labels, device, model, all_labels, all_outputs,loss_function):

    inputs, labels = inputs.to(device), labels.to(device)

    outputs = model(inputs)

    all_labels.extend(np.array(labels.cpu()))
    all_outputs.extend(np.array(outputs.detach().cpu()))

    loss = loss_function(outputs, labels)

    accuracy = compute_accuracy(labels, outputs)

    return all_labels, all_outputs, loss, accuracy


def validate_model(validation_loader, model, loss_function, device, validation_epoch_scores):
    
    model.eval()
    
    mini_batch_counter = 0
    running_loss = 0.0
    running_accuracy = 0.0
    all_outputs = []
    all_labels = []
    
    with tqdm(validation_loader, unit=" mini-batch") as progress_validation:
    
        for inputs, labels in progress_validation:
    
            progress_validation.set_description("              Validation step")
            all_labels, all_outputs, loss, accuracy = compute_model_outputs(inputs, labels, device, 
                                                                            model, all_labels, all_outputs, loss_function)
            
            running_loss += loss.item()
            running_accuracy += accuracy
            
            progress_validation.set_postfix(validation_loss=running_loss / (mini_batch_counter + 1),
                                            validation_accuracy=100. *(running_accuracy / (mini_batch_counter + 1)))
            
            mini_batch_counter += 1
    
    validation_epoch_scores = model_performances(np.array(all_labels), np.array(all_outputs),
                                                 running_loss / mini_batch_counter, validation_epoch_scores)
    
    return validation_epoch_scores


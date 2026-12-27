import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, 
                             f1_score, cohen_kappa_score, top_k_accuracy_score,
                             confusion_matrix, classification_report)
import pandas as pd
import plotly.express as px
import os



def vec_to_int(y_true, y_predicted):
    
    y_true = np.argmax(y_true, axis=1)
    y_predicted = np.argmax(y_predicted, axis=1)
    
    return y_true, y_predicted

def model_performances(y_true, y_predicted, loss, my_score_df):
    
    scores = []
    
    y_int_true, y_int_predicted = vec_to_int(y_true, y_predicted)
    
    scores.extend([loss])
    scores.extend([accuracy_score(y_int_true, y_int_predicted)])
    scores.extend([balanced_accuracy_score(y_int_true, y_int_predicted)])
    scores.extend([f1_score(y_int_true, y_int_predicted, average="macro")])
    scores.extend([cohen_kappa_score(y_int_true, y_int_predicted)])
    scores.extend([top_k_accuracy_score(y_int_true, y_predicted, k=2)])
    scores.extend([top_k_accuracy_score(y_int_true, y_predicted, k=3)])
    
    my_score_df.loc[len(my_score_df)] = scores
    
    return my_score_df

def plot_score_graphs(training_epoch_scores, validation_epoch_scores, results_path, my_folder_name):
    
    scores_to_plot = ["Loss", "Accuracy", "Balanced Accuracy", "F1-score",
                      "Kappa","Top 2 Accuracy", "Top 3 Accuracy"]
    
    for score_type in scores_to_plot:
        
        the_df = create_score_df(training_epoch_scores, validation_epoch_scores, score_type)
        
        fig = px.line(the_df, x="Epochs", y=score_type, color="Stage")
        
        fig.write_html(os.path.join(results_path, my_folder_name, score_type + ".html"))


def create_score_df(training_epoch_scores, validation_epoch_scores, score_type):
    
    train_df = pd.DataFrame(columns=["Epochs", "Stage", score_type])
    epochs = np.arange(1, training_epoch_scores.shape[0] + 1, 1)
    stage = ["Train"] * training_epoch_scores.shape[0]
    train_df["Epochs"] = epochs
    train_df["Stage"] = stage
    train_df[score_type] = training_epoch_scores[score_type]
    
    validation_df = pd.DataFrame(columns=["Epochs", "Stage", score_type])
    stage = ["Validation"] * training_epoch_scores.shape[0]
    validation_df["Epochs"] = epochs
    validation_df["Stage"] = stage
    validation_df[score_type] = validation_epoch_scores[score_type]
    
    score_df = pd.concat([train_df, validation_df])
    
    return score_df

def show_compute_model_performances(y_true, y_predicted, loss, my_score_df, classes, txt_file):
    
    scores = []
    
    y_int_true, y_int_predicted = vec_to_int(y_true, y_predicted)
    scores.extend([loss])
    
    accuracy = accuracy_score(y_int_true, y_int_predicted)
    print("Accuracy: " + str(accuracy))
    txt_file.write("Accuracy: " + str(accuracy))
    scores.extend([accuracy])
    
    balanced_accuracy = balanced_accuracy_score(y_int_true, y_int_predicted)
    print("Balanced Accuracy: " + str(balanced_accuracy))
    txt_file.write("Balanced Accuracy: " + str(balanced_accuracy))
    scores.extend([balanced_accuracy])
    
    f1 = f1_score(y_int_true, y_int_predicted, average="macro")
    print("F1-score: " + str(f1))
    txt_file.write("F1-score: " + str(f1))
    scores.extend([f1])
    
    kappa = cohen_kappa_score(y_int_true, y_int_predicted)
    print("Kappa: " + str(kappa))
    txt_file.write("Kappa: " + str(kappa))
    scores.extend([kappa])
    
    if y_true.shape[1] <= 100:
        print(confusion_matrix(y_int_true, y_int_predicted))
        txt_file.write(confusion_matrix(y_int_true, y_int_predicted))
    
    print(classification_report(y_int_true, y_int_predicted, target_names=classes))
    txt_file.write(classification_report(y_int_true, y_int_predicted, target_names=classes))
    
    top_2 = top_k_accuracy_score(y_int_true, y_predicted, k=2)
    print("Top 2 Accuracy: " + str(top_2))
    txt_file.write("Top 2 Accuracy: " + str(top_2))
    scores.extend([top_2])
    top_3 = top_k_accuracy_score(y_int_true, y_predicted, k=3)
    print("Top 3 Accuracy: " + str(top_3))
    txt_file.write("Top 3 Accuracy: " + str(top_3))
    scores.extend([top_3])
    
    my_score_df.loc[len(my_score_df)] = scores
    
    return my_score_df
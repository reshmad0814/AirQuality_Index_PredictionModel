from src.data_ingestion import data_loader
from scr.data_preprocessing import preprocessing
from scr.model_build import model_building



def main():
    df = data_loader()
    X_train,X_test,y_train,y_test = preprocessing(df)
    score = model_building(X_train,X_test,y_train,y_test)
    print(f'The Model Score is {score}')

main()
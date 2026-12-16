import pandas as pd
import os


def load_data():

  
    file_path = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    
    if os.path.exists(file_path):

    
        data = pd.read_csv(file_path)

        print("Dataset Loaded Successfully!")

     
        print("\nFirst Five Employee Records:")
        print(data.head())

       
        print("\nDataset Shape:")
        print(data.shape)

      
        print("\nDataset Columns:")
        print(data.columns.tolist())

        
        print("\nDataset Information:")
        data.info()

        return data

    else:
        print("Dataset File Not Found!")
        return None


# Execute the function
if __name__ == "__main__":
    load_data()
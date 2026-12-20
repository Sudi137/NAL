import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader


from DATALOADER import AIRFOIL_DATASET
from MODEL import AIRFOIL_GENERATOR

# Reproducibility:
torch.manual_seed(42)



#-------------------------------HYPERPARAMETERS------------------------------#
BATCH_SIZE = 64 #64
LEARNING_RATE = 0.0001#0.0001
EPOCHS = 50


#------------------------------CHOOSING DEVICE AND SAVIING--------------------#
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


#--------------------------------DATALOADERS:--------------------------------#

TRAIN_DATASET = AIRFOIL_DATASET(MODE='Train')
VAL_DATASET = AIRFOIL_DATASET(MODE='Val')

TRAIN_LOADER = DataLoader(TRAIN_DATASET, BATCH_SIZE, shuffle=True)
VAL_LOADER = DataLoader(VAL_DATASET, BATCH_SIZE, shuffle=True)


#--------------------------------MODEL:--------------------------------#
model = AIRFOIL_GENERATOR()
model = model.to(device)


#--------------------------------LOSS:--------------------------------#
loss_fn = torch.nn.HuberLoss(delta=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr= LEARNING_RATE)


#--------------------------------TRAINING AND TESTING LOOPS:--------------------------------#
model.train()

training_losses = []
test_losses = []

best_mse = np.inf   # init to infinity
best_weights = None
history = []


for epoch in tqdm(range(EPOCHS)):

    for input,output in TRAIN_LOADER:
        #print(input.shape,output.shape)
        optimizer.zero_grad()
        mini_batch_losses = []

        input = input.to(device, dtype=torch.float32)
        output = output.to(device, dtype=torch.float32)
        

        predicted_coeff = model(input)

        mini_batch_loss = loss_fn(predicted_coeff,output)
        #print(mini_batch_loss)
        mini_batch_losses.append(mini_batch_loss.item())
        
        mini_batch_loss.backward()
        optimizer.step()
        
    
    training_loss = np.mean(mini_batch_losses)
    training_losses.append(training_loss)


    # EVALUATION:
    model.eval()

    with torch.no_grad():
        for input,output in VAL_LOADER:
            mini_batch_losses = []

            input = input.to(device, dtype=torch.float32)
            output = output.to(device, dtype=torch.float32)

            predicted_coeff = model(input)

            mini_batch_loss = loss_fn(predicted_coeff,output)
            mini_batch_losses.append(mini_batch_loss.item())

    test_loss = np.mean(mini_batch_losses)
    test_losses.append(test_loss)    


torch.save(model.state_dict(), 'checkpt.pth')

#--------------------------------PLOTTING LOSS:--------------------------------#

epochs_list = range(EPOCHS)
epochs_list = [x + 1 for x in epochs_list]
plt.figure(figsize=(15,7))
plt.plot(epochs_list,training_losses,color='red',label='Training Loss')
plt.plot(epochs_list,test_losses,color='blue',label='Test Loss')
plt.xticks(epochs_list)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend() 
plt.show()



import pandas as pd

df_1 = pd.read_csv('COMPILED_AIRFOIL_DATA.csv', header = 0)

df_1.rename(columns= {'CST Coeff 1':'c1', 'CST Coeff 2': 'c2', 'CST Coeff 3': 'c3',
                    'CST Coeff 4':'c4', 'CST Coeff 5': 'c5', 'CST Coeff 6': 'c6',
                    'CST Coeff 7':'c7', 'CST Coeff 8': 'c8',
                    'AoA':'aoa', 'Cl': 'c_l', 'Cd': 'c_d'}, inplace = True)

df_2 = df_1[['Filename', 'aoa', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8','c_l', 'c_d']]

df = df_2.drop_duplicates(subset=['aoa', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 
                                  'c7', 'c8','c_l', 'c_d'])

#'Filename', 'aoa', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8',
#       'c_l', 'c_d'
# Separating out the features
features = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'aoa']

x = df[['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'aoa']].values

# Separating out the target coeff_of_lift
y = df[['c_l', 'c_d']].values

print('x.shape', x.shape)



#~~~~~~~~~~~~~~~~~~~~~~~~~~ Split data into Train, Val, and Test ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.25,random_state = 7, shuffle = True)

#sc = StandardScaler()
#x_train = sc.fit_transform(x_train)
#x_test = sc.transform(x_test)
# standardised data gave lower accuracy

x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

print("x_train.shape", x_train.shape)
print("x_test.shape", x_test.shape)

y_test_pred = model(x_test).detach().numpy()
y_train_pred = model(x_train).detach().numpy()


print('--'*25)
#mse = loss_fn(y_test_pred, y_test)
print("Baseline model results for C_l")
# The MSE
print(" Test MSE for C_l: %.4f" % mean_squared_error(y_test[:, 0], y_test_pred[:,0]))
# The R2_score: 1 is perfect prediction
print("Test R2_score for C_l: %.4f" % r2_score(y_test[:,0], y_test_pred[:,0]))

print(" Train MSE for C_l: %.4f" % mean_squared_error(y_train[:, 0], y_train_pred[:,0]))
# The R2_score: 1 is perfect prediction
print("Train R2_score for C_l: %.4f" % r2_score(y_train[:,0], y_train_pred[:,0]))



'''
print('-'*25)
print("Baseline model results for C_d")
# The MSE
print("MSE for C_d: %.4f" % mean_squared_error(y_test[:, 1], y_test_pred[:,1]))
# The R2_score: 1 is perfect prediction
print("R2_score for C_d: %.4f" % r2_score(y_test[:,1], y_test_pred[:,1]))
print('--'*25)
'''
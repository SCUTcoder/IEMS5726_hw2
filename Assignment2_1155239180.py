# 1155239180
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import torch
import torchaudio
from torchaudio import transforms
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim


# Problem 2
def problem_2(df, k=5, t=0.2):
    list = []
    # write your logic here, test is a dataframe
    # Split into train+validation and test sets with ratio (1-t):t
    train_val, test = train_test_split(df, test_size=t, random_state=42)
    
    # Calculate the size of each fold
    n = len(train_val)
    base_size = n // k
    remainder = n % k
    
    # Split train_val into k folds
    start_idx = 0
    for i in range(k):
        # Some folds get an extra sample if there's a remainder
        fold_size = base_size + (1 if i < remainder else 0)
        end_idx = start_idx + fold_size
        fold = train_val.iloc[start_idx:end_idx].reset_index(drop=True)
        list.append(fold)
        start_idx = end_idx
    
    return list, test

# Problem 3
def problem_3(filename, column_label):
    # write your logic here, df is a dataframe instead
    # Read the CSV file
    df = pd.read_csv(filename)
    
    # Perform one-hot encoding on the specified column
    df = pd.get_dummies(df, columns=[column_label])
    
    return df

# Problem 4
def problem_4(path):
    # Don't touch the settings below
    desired_length, n_fft, hop_len, n_mels, top_db = 100000, 1024, 256, 32, 80
    list_of_mel_spec_db = []
    # retrieve the list of files under path
    file_names = os.listdir(path)
    
    for file in file_names:
        # write your logic here: load audio file
        file_path = os.path.join(path, file)
        waveform, sample_rate = torchaudio.load(file_path)
        
        # get the current length of the waveform
        current_length = waveform.size(1)  # Size (channels, length)
    
        # write your logic here:
        # truncate the waveform, or pad the waveform with zeros
        if current_length > desired_length:
            waveform = waveform[:, :desired_length]  # Truncate
        elif current_length < desired_length:
            padding = desired_length - current_length
            waveform = torch.nn.functional.pad(waveform, (0, padding))  # Pad with zeros
        
        # write your logic here: define mel spec with the settings
        mel_transform = transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_len,
            n_mels=n_mels
        )
        
        # write your logic here: apply the transform to the waveform
        mel_spec = mel_transform(waveform)
        
        # write your logic here: convert to decibels with the settings
        mel_spec_db = transforms.AmplitudeToDB(top_db=top_db)(mel_spec)
        
        list_of_mel_spec_db.append(mel_spec_db)
        
    # convert the list to a tensor
    # assume all spec have the same shape
    mel_spec_tensor = torch.stack(list_of_mel_spec_db)

    return mel_spec_tensor

# Problem 5
class MyDataset(Dataset):
	def __init__(self, tensors):
		self.tensors = tensors
	def __len__(self):
		return len(self.tensors)
	def __getitem__(self, idx):
		return self.tensors[idx]

# write your autoencoder structure here
class AE(nn.Module):
    def __init__(self):
        super(AE, self).__init__()
        d = 2 * 32 * 391  # 24992
        self.encoder = nn.Sequential(
            nn.Linear(d, 8224),
            nn.ReLU(),
            nn.Linear(8224, 2056),
            nn.ReLU(),
            nn.Linear(2056, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2056),
            nn.ReLU(),
            nn.Linear(2056, 8224),
            nn.ReLU(),
            nn.Linear(8224, d),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded

def problem_5(tensor_file):
    loaded_tensor = torch.load(tensor_file, weights_only=True)
    dataset = MyDataset(loaded_tensor)
    dataloader = DataLoader(dataset, batch_size=25, shuffle=False)
    
    model = AE()
    loss_function = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-8)
    epochs = 20
    losses = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    for epoch in range(epochs):
        loss1 = []
        for audio in dataloader:
            audio = audio.view(-1, 2 * 32 * 391).to(device)
            reconstructed = model(audio)[0]
            loss = loss_function(reconstructed, audio)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss1.append(loss.item())
            
        losses.append(sum(loss1) / len(loss1))
            
    return losses

# Problem 6
def problem_6(tensor_file):
    # write your logic here
    # Improved autoencoder with batch normalization, dropout, and better architecture
    class ImprovedAE(nn.Module):
        def __init__(self):
            super(ImprovedAE, self).__init__()
            d = 2 * 32 * 391  # 24992
            
            # Encoder with LeakyReLU and BatchNorm
            self.encoder = nn.Sequential(
                nn.Linear(d, 8224),
                nn.BatchNorm1d(8224),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
                nn.Linear(8224, 2056),
                nn.BatchNorm1d(2056),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
                nn.Linear(2056, 1024),
                nn.BatchNorm1d(1024),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
                nn.Linear(1024, 512),
                nn.BatchNorm1d(512),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(0.2)
            )

            # Decoder with minimal dropout
            self.decoder = nn.Sequential(
                nn.Linear(256, 512),
                nn.BatchNorm1d(512),
                nn.LeakyReLU(0.2),
                nn.Linear(512, 1024),
                nn.BatchNorm1d(1024),
                nn.LeakyReLU(0.2),
                nn.Linear(1024, 2056),
                nn.BatchNorm1d(2056),
                nn.LeakyReLU(0.2),
                nn.Linear(2056, 8224),
                nn.BatchNorm1d(8224),
                nn.LeakyReLU(0.2),
                nn.Linear(8224, d),
                nn.Tanh()  # Tanh for normalized data
            )

        def forward(self, x):
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded, encoded
    
    # Load and normalize data
    loaded_tensor = torch.load(tensor_file, weights_only=True)
    
    # Normalize the tensor to [-1, 1] range for better training
    loaded_tensor_flat = loaded_tensor.view(loaded_tensor.size(0), -1)
    mean = loaded_tensor_flat.mean(dim=1, keepdim=True)
    std = loaded_tensor_flat.std(dim=1, keepdim=True) + 1e-8  # Add epsilon to avoid division by zero
    normalized_tensor = (loaded_tensor_flat - mean) / std
    normalized_tensor = normalized_tensor.view(loaded_tensor.shape)
    
    dataset = MyDataset(normalized_tensor)
    dataloader = DataLoader(dataset, batch_size=50, shuffle=True)  # Larger batch size
    
    model = ImprovedAE()
    loss_function = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)  # AdamW optimizer
    
    # Learning rate scheduler - reduces LR when loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    epochs = 20
    losses = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    for epoch in range(epochs):
        model.train()
        loss1 = []
        for audio in dataloader:
            audio = audio.view(-1, 2 * 32 * 391).to(device)
            reconstructed = model(audio)[0]
            loss = loss_function(reconstructed, audio)
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            loss1.append(loss.item())
        
        avg_loss = sum(loss1) / len(loss1)
        losses.append(avg_loss)
        
        # Update learning rate based on loss
        scheduler.step(avg_loss)
    
    return losses


if __name__ == "__main__":
    # Testing: Problem 2
    df = pd.read_csv("problem2.csv")
    list, test = problem_2(df, k=5, t=0.2)
   
    for item in list:
        print("Segment: ", item.shape)
    print("Testing: ", test.shape)


    # Testing: Problem 3
    df = problem_3("problem3.csv","color")
    print(df)
   
   
    # Testing: Problem 4
    # Check if TRAIN folder exists
    if os.path.exists("TRAIN") and os.path.isdir("TRAIN"):
        print("Problem 4: TRAIN folder found, processing audio files...")
        tensor = problem_4("TRAIN")
        print("Type of tensor:", type(tensor))
        print("Shape of tensor:", tensor.shape)
        torch.save(tensor, "problem_4.pt")
        print("Saved tensor to problem_4.pt")
    else:
        print("Problem 4: TRAIN folder not found, using existing problem_4.pt file")
        if os.path.exists("problem_4.pt"):
            print("problem_4.pt file exists and will be used for Problem 5 and 6")
        else:
            print("WARNING: problem_4.pt file not found! Problem 5 and 6 may fail.")

    
    # Testing: Problem 5
    losses = []
    losses = problem_5("problem_4.pt")
    i = 1
    for loss in losses:
        print(f"Epoch {i}/20, Loss: {loss:.6f}")
        i += 1
    
    
    # Testing: Problem 6
    losses = []
    losses = problem_6("problem_4.pt")
    i = 1
    for loss in losses:
        print(f"Epoch {i}/20, Loss: {loss:.6f}")
        i += 1

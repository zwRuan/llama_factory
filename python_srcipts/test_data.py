from transformers import AutoTokenizer
import pandas as pd

# Load tokenizer (use the tokenizer that corresponds to the model you are using)
tokenizer = AutoTokenizer.from_pretrained('llama3')  # Adjust this according to your model

# Function to calculate the token length of each example in the dataset
def get_token_lengths(data):
    lengths = []
    for _, entry in data.iterrows():
        # Combine instruction and input, as per your dataset structure
        text = entry['problem']  # Instruction text
        if 'input' in entry:  # Include input text if available
            text += entry['input']
        tokenized = tokenizer.encode(text, truncation=False)
        lengths.append(len(tokenized))
    return lengths

# Load your dataset (replace with actual path)
data_dir = '/volume/pt-train/users/wzhang/ghchen/rzw/DATA/NuminaMath-CoT/data'
data = load_parquet_files(data_dir)

# Calculate the token lengths
token_lengths = get_token_lengths(data)

# Convert to a DataFrame for easier analysis
length_df = pd.DataFrame(token_lengths, columns=["token_length"])

# Display some statistics
print(length_df.describe())  # Shows min, max, mean, and percentiles

# You can also plot the distribution
import matplotlib.pyplot as plt
length_df['token_length'].hist(bins=50)
plt.xlabel('Token Length')
plt.ylabel('Frequency')
plt.title('Distribution of Token Lengths')
plt.show()

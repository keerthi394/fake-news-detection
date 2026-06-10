import pandas as pd

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

print("Fake columns:", fake.columns)
print("True columns:", true.columns)

# Add labels
fake["label"] = "FAKE"
true["label"] = "REAL"

# Use correct text column
# In Reuters dataset, full article is in 'text'
fake = fake[["text", "label"]]
true = true[["text", "label"]]

# Combine both
news = pd.concat([fake, true], axis=0)

# Save final dataset
news.to_csv("news.csv", index=False)

print("news.csv created successfully")

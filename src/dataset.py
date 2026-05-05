import pandas as pd
import random
import os

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

def generate_dataset():
    """
    Generates a balanced synthetic dataset for email intent classification.
    Labels: enquiry, complaint, request, payment, follow-up
    Total rows: 150 (30 per label)
    """
    intents = {
        "enquiry": [
            "Can you tell me more about your pricing?",
            "What are the features of the premium plan?",
            "Do you offer discounts for students?",
            "How does the integration work?",
            "Where can I find the documentation?",
            "Is there a free trial available?"
        ],
        "complaint": [
            "The service is completely down for me.",
            "I'm very disappointed with the recent update.",
            "This software is full of bugs.",
            "My account was charged twice by mistake.",
            "I have been waiting for a response for days.",
            "The app keeps crashing on startup."
        ],
        "request": [
            "Please cancel my subscription.",
            "I would like to request a feature.",
            "Can you reset my password?",
            "Please send me the invoice for last month.",
            "Could you update my billing address?",
            "I need an extension on my trial period."
        ],
        "payment": [
            "I just paid my bill online.",
            "Here is the receipt for the transaction.",
            "My credit card is expiring soon.",
            "How can I update my payment method?",
            "The payment failed due to insufficient funds.",
            "Has my recent payment been processed?"
        ],
        "follow-up": [
            "Just checking in on my previous email.",
            "Did you receive my last message?",
            "Any updates on the ticket I submitted?",
            "I am following up regarding the bug report.",
            "When can I expect a resolution?",
            "Still waiting to hear back from you."
        ]
    }

    data = []
    
    # Generate 30 samples per intent to get exactly 150 rows
    for intent, templates in intents.items():
        for i in range(30):
            # We add some variation by mixing templates with numbers/dates if needed, 
            # or just repeat the base templates (since it's a basic prototype)
            template = random.choice(templates)
            # small variation to make strings unique
            variation = f"{template} [Ref: {random.randint(1000, 9999)}]" if random.random() > 0.5 else template
            data.append({"email_text": variation, "label": intent})
            
    # Shuffle the dataset
    random.shuffle(data)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    output_path = "data/emails.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated and saved to {output_path}")
    print(f"Total Rows: {len(df)}")
    print("Class Distribution:")
    print(df['label'].value_counts())
    
    return df

if __name__ == "__main__":
    generate_dataset()

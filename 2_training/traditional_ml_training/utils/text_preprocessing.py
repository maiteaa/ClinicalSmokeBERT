# For text functions 

# Function to expand contractions in text
def expand_contractions(text):
    import contractions
    return contractions.fix(text)

# Function to clean and preprocess text
def preprocess_text(text):
    import re
    text = expand_contractions(text)       # Expand contractions
    text = re.sub(r'\W', ' ', text)        # Remove special characters
    text = re.sub("[0-9]+", '', text)     # Remove digits    
    text = re.sub(r'\s+', ' ', text)       # Remove extra spaces
    return text.strip().lower()            # Convert to lowercase and strip extra spaces

# Function to prepare data
def prepare_data(df, text_col, label_col, test_size=0.2, random_state=42):
    from sklearn.model_selection import train_test_split
    import pandas as pd
    """
    Preprocesses text and splits data into train/test sets.

    Parameters:
        df (pd.DataFrame): The full dataset
        text_col (str): Name of the column containing text data
        label_col (str): Name of the column containing labels
        test_size (float): Proportion of the data to use as test set
        random_state (int): Seed for reproducibility
    
    Prints: 
        label distribution.

    Returns:
        X_train, X_test, y_train, y_test: Split and preprocessed data

    """
    # Apply preprocessing to the text column
    Z = df[text_col].apply(preprocess_text)

    # Extract labels
    y = df[label_col]

    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        Z, y, test_size=test_size, stratify=y, random_state=random_state
    )

    print("Train and test datasets created successfully")

    # Helper function for summary table
    def get_label_stats(y_data, name):
        counts = y_data.value_counts()
        props = y_data.value_counts(normalize=True)
        return pd.DataFrame({
            f'{name}_count': counts,
            f'{name}_prop': props.round(3)
        })

    # Combine train and test stats
    train_stats = get_label_stats(y_train, 'train')
    test_stats = get_label_stats(y_test, 'test')
    summary_table = pd.concat([train_stats, test_stats], axis=1).fillna(0)

    # Print the summary
    print("\n Label distribution in train and test sets:")
    print(summary_table)

    return X_train, X_test, y_train, y_test

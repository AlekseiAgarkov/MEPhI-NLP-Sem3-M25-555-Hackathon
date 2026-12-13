import pandas as pd
from datasets import Dataset, DatasetDict, Features, ClassLabel, Value, Sequence
from huggingface_hub import HfApi, create_repo
from sklearn.model_selection import train_test_split


def convert_labels(example, label2id):
    example["labels"] = [label2id[l] for l in example["labels"]]
    return example


def create_repo_and_upload(dataset_dict, api: HfApi, dataset_path: str, repo_name: str, private=True):
    create_repo(repo_name, repo_type="dataset", exist_ok=True)
    dataset_dict.push_to_hub(repo_name, private=private, commit_message="Initial commit")

    api.upload_file(
        path_or_fileobj=f"{dataset_path}/README.md",
        path_in_repo="README.md",
        repo_type="dataset",
        repo_id=repo_name,
    )

    print(f"Dataset uploaded to: https://huggingface.co/datasets/{repo_name}")


def create_repo_and_upload_model(api: HfApi, repo_name: str, model_folder: str, private=True):
    create_repo(repo_name, repo_type="dataset", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=model_folder,
        repo_id=repo_name,
        repo_type="model",
        commit_message="Upload trained model"
    )

    print(f"Upload complete: https://huggingface.co/{repo_name}")


def create_hf_dataset(df: pd.DataFrame,
                      labels: list,
                      label2id: dict,
                      label_col: str = 'labels',
                      test_size=0.2,
                      random_state=42):
    df_exploded = df.explode('labels')
    df_labels = set(df_exploded['labels'].unique())
    labels_match = (df_labels == set(labels))
    df_labels_is_subset_of_labels = df_labels.issubset(set(labels))
    assert len(df_exploded[df_exploded['labels'].isna()]['conversation_id'].unique()) == 0, "check NA values"
    assert labels_match or df_labels_is_subset_of_labels, "labels don't match, check df labels is a subset of labels"

    features = Features({
        "conversation_id": Value("string"),
        "date_time": Value("string"),
        "text": Value("string"),
        "labels": Sequence(ClassLabel(names=labels))
    })

    conversation_ids = df.drop_duplicates(subset=['conversation_id']).reset_index(drop=True)

    X = conversation_ids['conversation_id']
    y = conversation_ids[label_col]

    X_train_ids, X_test_ids = train_test_split(X, test_size=test_size, random_state=random_state)

    X_train = df.loc[df['conversation_id'].isin(X_train_ids), ['conversation_id', 'date_time', 'text']]
    X_test = df.loc[df['conversation_id'].isin(X_test_ids), ['conversation_id', 'date_time', 'text']]

    y_train = df.loc[df['conversation_id'].isin(X_train_ids), label_col]
    y_test = df.loc[df['conversation_id'].isin(X_test_ids), label_col]

    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test_df = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)

    model_train = Dataset.from_pandas(train_df)
    model_test = Dataset.from_pandas(test_df)

    model_train = model_train.map(lambda row: convert_labels(example=row, label2id=label2id))
    model_test = model_test.map(lambda row: convert_labels(example=row, label2id=label2id))

    model_train = model_train.cast(features)
    model_test = model_test.cast(features)

    return DatasetDict({"train": model_train, "test": model_test}), features

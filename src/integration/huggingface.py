from huggingface_hub import HfApi, create_repo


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

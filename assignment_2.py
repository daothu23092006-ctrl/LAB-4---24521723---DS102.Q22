import torch
from torch import nn
from torch.utils.data import DataLoader
import os
from shutil import copyfile
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer

from vocab import Vocab
from dataset import PhoMTDataset, collate_fn
from LSTM_Bahdanau_attn import Seq2seqLSTM

device = "cuda" if torch.cuda.is_available() else "cpu"

class WhitespaceTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return text.split()

scorers = {
    "rouge": RougeScorer(["rougeL"], tokenizer=WhitespaceTokenizer()).score
}

def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            # forward pass
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)

            loss = model(input_ids, output_ids)

            # backward pass
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            running_loss += loss.item()

            # update the training status
            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

def compute_scores(refer: str, hypo: str) -> dict:
    scores = {
        "rouge-L": scorers["rouge"](refer, hypo)["rougeL"].fmeasure
    }

    return scores

def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader) -> dict:
    model.eval()
    results = []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            with torch.no_grad():
                predicted_ids = model.predict(input_ids)

            refs = model.vocab.decode_sentence(output_ids, "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(refs, hypos):
                scores = compute_scores(ref, hypo)
                results.append({
                    "ref": ref,
                    "hypo": hypo,
                    "scores": scores
                })

            pbar.update()

    # average the scores over the whole dataset
    avg_scores = {}
    for score_name in results[0]["scores"]:
        avg_scores[score_name] = sum(result["scores"][score_name] for result in results) / len(results)

    return {
        "scores": avg_scores,
        "results": results
    }

def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))

def main(
        d_model: int,
        dropout: float,
        data_path: str,
        train_path: str,
        dev_path: str,
        test_path: str,
        checkpoint_path: str = "checkpoints"):

    vocab = Vocab(data_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    score_name = "rouge-L"

    epoch = 0
    learning_rate = 0.001
    allowed_patience = 5
    best_score = 0
    patience = 0

    model = Seq2seqLSTM(
        d_model=d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=dropout,
        vocab=vocab
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98))

    while True:
        train(epoch, model, train_dataloader, optim)
        # val scores
        results = evaluate_metrics(epoch, model, dev_dataloader)
        scores = results["scores"]
        print(f"Dev scores: {scores}")
        score = scores[score_name]

        # Prepare for next epoch
        is_the_best_model = False
        if score > best_score:
            best_score = score
            patience = 0
            is_the_best_model = True
        else:
            patience += 1

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict()
        }, checkpoint_path)

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"),
                os.path.join(checkpoint_path, "best_model.pth")
            )

        if patience == allowed_patience:
            break

        epoch += 1

    # test with the best model on dev set
    best_model_path = os.path.join(checkpoint_path, "best_model.pth")
    if os.path.isfile(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])

    results = evaluate_metrics(epoch, model, test_dataloader)
    scores = results["scores"]
    print(f"Test scores: {scores}")

if __name__ == "__main__":
    main(
        d_model=256,
        dropout=0.1,
        data_path="datasets",
        train_path="datasets/small-train.json",
        dev_path="datasets/small-dev.json",
        test_path="datasets/small-test.json",
        checkpoint_path="checkpoints_assignment_2"
    )

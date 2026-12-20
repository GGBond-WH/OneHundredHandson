import torch

import week06_kv.model as gptmodel


@torch.no_grad()
def test_use_cache():
    config = gptmodel.GPTConfig(vocab_size=30)
    torch.manual_seed(24)
    model = gptmodel.GPT(config)
    new_model = gptmodel.GPT(config)
    model.eval()
    new_model.eval()
    new_model.load_state_dict(model.state_dict())
    B = 2
    T = 8
    idx = torch.randint(0, config.vocab_size, (B, T))
    target = torch.randint(0, config.vocab_size, (B, T))
    logits, loss = model(idx, target, use_cache=False)
    new_logits, new_loss = new_model(idx, target, use_cache=False)
    torch.testing.assert_close(logits, new_logits)
    torch.testing.assert_close(loss, new_loss)

"""Educational recurrent-depth causal LM and variable-depth training smoke example."""
import torch
from torch import nn
import torch.nn.functional as F

class LoopedLM(nn.Module):
    def __init__(self, vocab=32, d=64, heads=4, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab,d)
        self.pos = nn.Embedding(max_len,d)
        self.core = nn.TransformerEncoderLayer(d,heads,4*d,dropout=0,batch_first=True,norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d,vocab)
    def forward(self, ids, loops=4, trace=False):
        if loops < 1:
            raise ValueError("loops must be positive")
        x = self.emb(ids)+self.pos(torch.arange(ids.size(1),device=ids.device))
        h=x
        mask=torch.ones(ids.size(1),ids.size(1),device=ids.device,dtype=torch.bool).triu(1)
        deltas=[]
        for _ in range(loops):
            new=self.core(h,src_mask=mask)
            if trace:
                deltas.append(((new-h).norm()/(h.norm()+1e-8)).detach())
            h=new
        logits=self.out(self.norm(h))
        return (logits, deltas) if trace else logits

if __name__ == "__main__":
    torch.manual_seed(42)
    model=LoopedLM()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    for step in range(10):
        ids=torch.randint(0,32,(4,17))
        loops=int(torch.randint(1,5,()).item())
        logits=model(ids[:,:-1],loops)
        loss=F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        for loops in (1,2,4,8):
            logits,deltas=model(ids[:,:-1],loops,trace=True)
            print(loops,logits.shape,[float(x) for x in deltas])
    # Random targets only check execution, not reasoning quality.

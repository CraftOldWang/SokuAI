"""Portable PyTorch inference for exported generic-macro-v3 JSON/bin or a training checkpoint.

policy = TorchMacroPolicy.from_export(filename, device="cuda")
macro_logits, output, hidden = policy.step(own, env, own_action, opp_action, own_cards, opp_cards, hidden)
delay_logits = policy.delay_logits(output, chosen_macro)

Inputs are raw actor-facing float32 observations and raw integer action/card IDs.
Use hidden=None at the start of an episode. Inputs may be single decisions or batched
along leading dimensions. Apply legal macro and delay masks before policy selection.
"""
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch
from torch.nn import functional as F


class TorchMacroPolicy:
    """FP32 model values and recurrent state; double accumulation at JS operation boundaries."""

    def __init__(self, metadata, weights, device="cpu"):
        if metadata["arch"]!="gru_macro" or metadata["macroSchema"]!="generic-macro-v3":
            raise ValueError("Expected an exported generic-macro-v3 policy")
        self.device=torch.device(device)
        # Trained parameters are float32. Keep exact widened copies of affine
        # and normalization coefficients so deployment never re-transfers them.
        self.weights={}
        for name,raw in weights.items():
            original=torch.as_tensor(raw,dtype=torch.float32,device=self.device).detach()
            self.weights[name]=original if "_emb.weight" in name else original.double()
        self.hidden_dim=int(metadata["hiddenDim"])
        self.stats={k:torch.as_tensor(metadata[k],dtype=torch.float32,device=self.device)
                    for k in ("selfMean","selfStd","envMean","envStd")}
        self.vocab={}
        for name in ("selfVocab","oppVocab"):
            pairs=sorted((int(k),int(v)) for k,v in metadata[name].items())
            if not pairs: raise ValueError("Empty action vocabulary")
            self.vocab[name]=tuple(torch.tensor(a,dtype=torch.long,device=self.device) for a in zip(*pairs))

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        """Load a trusted PPO or BC .pt (or an already loaded checkpoint dictionary)."""
        if isinstance(checkpoint,(str,Path)):
            checkpoint=torch.load(checkpoint,map_location="cpu",weights_only=False)
        mapping={"arch":"arch","macroSchema":"macro_schema","hiddenDim":"hidden_dim","selfMean":"self_mean",
                 "selfStd":"self_std","envMean":"env_mean","envStd":"env_std","selfVocab":"self_vocab","oppVocab":"opp_vocab"}
        return cls({key:checkpoint[field] for key,field in mapping.items()},checkpoint["model_state"],device)

    @classmethod
    def from_export(cls, filename, device="cpu"):
        """Load either published artifact without a source-repository dependency."""
        path=Path(filename)
        if path.suffix==".json":
            meta=json.loads(path.read_bytes());weights=meta.pop("weights")
        elif path.suffix==".bin":
            blob=path.read_bytes()
            size,=struct.unpack_from("<I",blob)
            if size==0 or size>len(blob)-4: raise ValueError("Truncated binary metadata")
            meta=json.loads(blob[4:4+size]);cursor=4+size;weights={}
            for name,shape in meta["tensors"]:
                if name in weights or not all(isinstance(n,int) and n>0 for n in shape):
                    raise ValueError("Invalid binary tensor descriptor")
                count=math.prod(shape)
                if cursor+count*4>len(blob):raise ValueError("Truncated binary tensor")
                weights[name]=np.frombuffer(blob,dtype="<f4",count=count,offset=cursor).reshape(shape).copy()
                cursor+=count*4
            if cursor!=len(blob):raise ValueError("Unexpected trailing binary tensor bytes")
        else:
            raise ValueError("Expected .json or .bin")
        return cls(meta,weights,device)

    def _float(self, value):
        return torch.as_tensor(value,dtype=torch.float32,device=self.device)

    def _long(self, value):
        return torch.as_tensor(value,dtype=torch.long,device=self.device)

    def _token(self, raw, vocabulary):
        raw=self._long(raw)
        ids,tokens=self.vocab[vocabulary]
        index=torch.searchsorted(ids,raw.contiguous()).clamp(max=len(ids)-1)
        return torch.where(ids[index]==raw,tokens[index],0)

    def _linear(self, x, name):
        return F.linear(x.double(),self.weights[name+".weight"],self.weights[name+".bias"]).float()

    def _norm(self, x, name):
        x=x.double()
        centered=x-x.mean(-1,keepdim=True)
        invstd=torch.rsqrt((centered*centered).mean(-1,keepdim=True)+1e-5)
        return (centered*invstd*self.weights[name+".weight"]+self.weights[name+".bias"]).float()

    def _hand(self, cards, name):
        ids=self._long(cards)
        table=self.weights[name+"_card_emb.weight"]
        return table[torch.where((ids>=0)&(ids<len(table)),ids,0)].flatten(-2)

    @torch.inference_mode()
    def step(self, own, env, own_action, opp_action, own_cards, opp_cards, hidden=None):
        own=(self._float(own)-self.stats["selfMean"])/self.stats["selfStd"]
        env=(self._float(env)-self.stats["envMean"])/self.stats["envStd"]
        if hidden is None:
            hidden=own.new_zeros((*own.shape[:-1],self.hidden_dim))
        h=self._float(hidden)
        layers=[own,env,self._hand(own_cards,"self"),self._hand(opp_cards,"opp"),
                self.weights["self_act_emb.weight"][self._token(own_action,"selfVocab")],
                self.weights["opp_act_emb.weight"][self._token(opp_action,"oppVocab")]]
        encoded=self._norm(self._linear(torch.cat(layers,-1),"enc.0"),"enc.1").double()
        encoded=(encoded/(1+torch.exp(-encoded))).float()
        def gates(x,which):
            return F.linear(x.double(),self.weights["gru.weight_"+which+"_l0"],
                            self.weights["gru.bias_"+which+"_l0"]).float().double().chunk(3,dim=-1)
        xr,xz,xn=gates(encoded,"ih");hr,hz,hn=gates(h,"hh")
        r=torch.sigmoid(xr+hr);z=torch.sigmoid(xz+hz)
        new_h=((1-z)*torch.tanh(xn+r*hn)+z*h.double()).float()
        out=self._norm(new_h,"out_ln")
        return self._linear(out,"macro_head"),out,new_h

    @torch.inference_mode()
    def delay_logits(self, output, macro):
        ids=self._long(macro)
        if ((ids<0)|(ids>=len(self.weights["macro_emb.weight"]))).any():
            raise ValueError("Macro ID out of bounds")
        x=torch.cat((self._float(output),self.weights["macro_emb.weight"][ids]),dim=-1)
        z=self._linear(x,"delay_head.0").double()
        # Match the deployed delay head's Abramowitz-Stegun erf in GELU.
        a=z/math.sqrt(2);t=1/(1+.3275911*a.abs())
        poly=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t
        erf=torch.sign(a)*(1-poly*torch.exp(-a*a))
        return self._linear((z*.5*(1+erf)).float(),"delay_head.2")

import torch
from torch import FloatTensor
import time

from . import AbstractWatermarkCode, AbstractReweight, Aligned_WatermarkCode
import pickle


def lists_from_labels(labels, offset=32000):
    from collections import defaultdict

    communities = defaultdict(list)
    for node, label in enumerate(labels):
        communities[label].append(node + offset)
    return list(communities.values())


class Cluster_N_Reweight_new(AbstractReweight):
    watermark_code_type = Aligned_WatermarkCode

    def __init__(self, n: float, seed=200, model_str: str = "spirit-lm-base-7b"):
        self.n = n
        self.seed = seed
        self.model_str = model_str

        if "spirit" in model_str.lower():
            # SpiritLM: 501 audio tokens
            self.audio_token_start = 32002  # first token
            self.audio_token_end = 32502    # last token
            self.vocab_size = 32512
            self.clusters_path = "models/embeddings/clusterings/spiritlm_leiden_clusterings.pkl"
        elif "speech" in model_str.lower():
            # SpeechGPT: 1000 audio tokens
            self.audio_token_start = 32000  # first token
            self.audio_token_end = 32999    # last token
            self.vocab_size = 33006
            self.clusters_path = "models/embeddings/clusterings/speechgpt_leiden_clusterings.pkl"
        
        self.splits = self.create_synonym_splits()

    def __repr__(self):
        return f"Cluster_N_Reweight(n={self.n}, seed={self.seed}, model_str='{self.model_str}')"
    
    # def distribute_tokens_evenly(self, n, audio_token_start=32002, audio_token_end=32502, total_token_count=32512):
    #     # Step 1: Separate audio and text token IDs
    #     audio_tokens = list(range(audio_token_start, audio_token_end + 1))
    #     text_tokens = [i for i in range(total_token_count) if i < audio_token_start or i > audio_token_end]

    #     # Step 2: Create empty buckets
    #     token_buckets = [[] for _ in range(n)]

    #     # Step 3: Distribute audio tokens round-robin
    #     for idx, token in enumerate(audio_tokens):
    #         token_buckets[idx % n].append(token)

    #     # Step 4: Distribute text tokens round-robin
    #     for idx, token in enumerate(text_tokens):
    #         token_buckets[idx % n].append(token)

    #     return token_buckets
    
    def distribute_tokens_evenly(self, n, vocab_size=32512):
        token_buckets = [[] for _ in range(n)]
        for token in range(vocab_size):
            token_buckets[token % n].append(token)
        return token_buckets


    def create_synonym_splits(self):
        with open(self.clusters_path, "rb") as f:
            clusterings = pickle.load(f)[self.seed]

        clusterings = lists_from_labels(clusterings, offset=self.audio_token_start)
    
        clusters = {}
        for cluster_id, token_ids in enumerate(clusterings):
            for token_id in token_ids:
                clusters[token_id] = cluster_id

        # If the clusters are more than the splits, merge them
        if self.n < len(clusterings):
            splits = self.merge_clusters(clusterings, self.n)
        else:
            splits = [[] for _ in range(self.n)]
            for token in clusters.keys():
                splits[clusters[token] % self.n].append(token)

        # Distribute the rest of the audio tokens evenly
        for token in range(self.audio_token_start, self.audio_token_end):
            if token not in clusters.keys():
                min_split = torch.argmin(torch.tensor([len(split) for split in splits]))
                splits[min_split].append(token)
    
        # Chunk the non-audio tokens
        for token in list(range(0, self.audio_token_start)) + list(range(self.audio_token_end, self.vocab_size)):
            splits[token % self.n].append(token)

        return splits
    

    def merge_clusters(self, clusterings, n):
        """
        Merge k clusters into n balanced clusters by size.
        
        Args:
            clusters (List[List[Any]]): k input clusters.
            n (int): number of output clusters (n < k).

        Returns:
            List[List[Any]]: n balanced clusters.
        """
        import heapq

        # Sort input clusters by size (descending) to greedily balance large clusters
        clusterings = sorted(clusterings, key=len, reverse=True)

        # Use a min-heap to keep track of current size of each output cluster
        merged = [[] for _ in range(n)]
        heap = [(0, i) for i in range(n)]  # (total size, index)
        heapq.heapify(heap)

        for cluster in clusterings:
            size, idx = heapq.heappop(heap)
            merged[idx].extend(cluster)
            heapq.heappush(heap, (size + len(cluster), idx))

        return merged


    def create_cluster_splits(self, vocab_size=32512):
        clusters_path = "models/embeddings/clusterings/spiritlm_even_clusterings.pkl"
        with open(clusters_path, "rb") as f:
            clusterings = pickle.load(f)

        clusters = {
            (token_id + 32002): cluster_id
            for token_id, cluster_id in enumerate(clusterings[self.n][0])
        }
        del clusterings

        splits = [[] for _ in range(self.n)]
        for token in clusters.keys():
            splits[clusters[token]].append(token)
        for token in range(vocab_size):
            if token not in clusters.keys():
                min_split = torch.argmin(torch.tensor([len(split) for split in splits]))
                splits[min_split].append(token)
        return splits


    def reweight_logits(
        self, code: AbstractWatermarkCode, p_logits: FloatTensor
    ) -> FloatTensor:
        """
        \textbf{$\gamma$-reweight:}
        Let the watermark code space $\mathcal{E}$ be the set of all bijective function between symbol set $\Sigma$ and a set of number $[\abs{\Sigma}]=\{1,\dots,\abs{\Sigma}\}$, where $\abs{\Sigma}$ is the size of symbol set $\Sigma$.
        Essentially, any watermark code $E$ is an indexing function for symbol set $\Sigma$, and also assign an order on $\Sigma$. Let $P_E$ be the uniform probability on $\mathcal{E}$, it would be easy to sample a watermark code $E$ by randomly shuffle the symbol list.

        Assume the original distribution is $P_T(t)\in\Delta_\Sigma,\forall t\in\Sigma$.
        We interpret watermark code $E:\Sigma\to[\abs{\Sigma}]$ as a indexing function and we introduce parameter $\gamma$ to control the strength of watermark.
        % Use the hash of
        % $E$ as a pseudorandom number seed and sample a random permutation $\sigma:\Sigma\to N$.
        Then we construct auxiliary functions
        % $F_I(i)=P_{t\sim P_T}(E(t)\leq i),$
        $F_I(i)=\sum_{t\in\Sigma} \mathbf{1}(E(t)\leq i) P_T(t),$
        $F_S(s)=\begin{cases}(1-\gamma)s & s\leq\frac{1}{2}\\-\gamma+(1+\gamma)s ~~~& s>\frac{1}{2}\end{cases},$
        $F_{I'}(i)=F_S(F_I(i)).$
        The new distribution is given by $P_{T'}(t)=F_{I'}(E(t))-F_{I'}(E(t)-1)$.
        """

        def set_nan_to_zero(x):
            x[torch.isnan(x)]=0
            return x
            
        start = time.time()
        # s_ means shuffled
        s_logits = torch.gather(p_logits, -1, code.shuffle) #torch.Size([256, 50264])

        s_logits = p_logits

        s_probs=torch.softmax(s_logits,dim=-1)
        bsz,vocab_size=s_logits.shape

        splits = self.splits
        
        split_k=code.split_k.to(s_logits.device)
        
        split_sums=[]
        if self.n==vocab_size:
            split_sums=s_probs
        elif vocab_size%self.n==0:
            split_sums=s_probs.view(bsz,self.n,vocab_size//self.n).sum(dim=-1)
        else:
            for n_idx in range(self.n):
                cur_split=splits[n_idx]
                split_sums.append(s_probs[:,cur_split].sum(dim=-1,keepdim=True))
        
            split_sums=torch.cat(split_sums,dim=-1) #[bsz,n]
        scales=torch.minimum(self.n*torch.ones_like(split_sums).to(s_probs.device),1/split_sums) #[bsz,n]
        
        overflow_scales=(self.n*split_sums-1)/split_sums #[bsz,n] note: might be negative or nan
        overflow_scales=set_nan_to_zero(overflow_scales)
        overflow_scales[overflow_scales<0]=0 #[bsz,n]
        
        target_scales=scales[range(bsz),split_k] #[bsz]
        target_sums=split_sums[range(bsz),split_k] #[bsz]
        
        remain_sums=1-target_scales*target_sums #[bsz]
        overflow_sums=(overflow_scales*split_sums).sum(dim=-1) #[bsz]
        fill_scale=remain_sums/overflow_sums #[bsz]
        fill_scale=set_nan_to_zero(fill_scale) #[bsz]
        
        split_mask=torch.arange(0,self.n).to(s_logits.device).view(1,-1).repeat(bsz,1)==split_k.view(-1,1).repeat(1,self.n)
        final_scale=torch.where(split_mask,target_scales.view(-1,1).repeat(1,self.n),fill_scale.view(-1,1)*overflow_scales) #[bsz,n]
        
        reweighted_s_probs=torch.zeros_like(s_probs).to(s_logits.device)

        nan = torch.isnan(final_scale).nonzero().squeeze()
        if nan.numel() > 0:
            print("fill_scale", fill_scale)
            print("split_mask", split_mask)
            print("final scale", final_scale)
            print("split", split_k)

            # Check if all splits have at least some audio tokens
            for i, split in enumerate(splits):
                if not any((token >= self.audio_token_start and token <= self.audio_token_end) for token in split):
                    print(f"No audio token in split {i}")
        
        if self.n==vocab_size:
            reweighted_s_probs=final_scale*s_probs
        elif vocab_size%self.n==0:
            reweighted_s_probs=final_scale.view(bsz,self.n,1).expand((-1,-1,vocab_size//self.n)).reshape(bsz,vocab_size)*s_probs
        else:
            for n_idx in range(self.n):
                cur_split=splits[n_idx]
                reweighted_s_probs[:,cur_split]=final_scale[:,n_idx].view(-1,1)*s_probs[:,cur_split]
        
        reweighted_s_probs[reweighted_s_probs<0]=0
        
        reweighted_s_logits=torch.log(reweighted_s_probs)
        reweighted_logits=torch.gather(reweighted_s_logits, -1, code.unshuffle)

        reweighted_logits = reweighted_s_logits
        return reweighted_logits

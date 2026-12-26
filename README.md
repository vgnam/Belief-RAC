# Belief-RAC: Belief-Aware Multi-Agent Reinforcement Learning

[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?labelColor=555555&logo=adobeacrobatreader&logoColor=white)](paper/Belief-RAC.pdf)
![SOICT: 2026 Oral](https://img.shields.io/badge/SOICT-2026_Oral-7e57c2?labelColor=555555)
![Python: 3.11](https://img.shields.io/badge/Python-3.11-3776ab?labelColor=555555&logo=python&logoColor=white)
[![Environment: MATE](https://img.shields.io/badge/Environment-MATE-0f8a78?labelColor=555555)](https://github.com/XuehaiPan/mate)

Do Thi Phuong Thao<sup>1,4</sup>, Vu Gia Nam<sup>2</sup>, Nguyen Khanh Long<sup>2</sup>, Nguyen Minh Loc<sup>2</sup>, Nguyen Thi Hanh<sup>3,*</sup>

<sup>1</sup> Phenikaa School of Computing, Phenikaa University &nbsp; <sup>2</sup> Hanoi University of Science and Technology &nbsp; <sup>3</sup> Phenikaa School of Interdisciplinary Digital Technology, Phenikaa University &nbsp; <sup>4</sup> Hanoi University &nbsp; <sup>*</sup> Corresponding author

## News

- **2026**: *Belief-Aware Deep Multi-Agent Reinforcement Learning for Decentralized Visual Sensor Networks* has been accepted at **SOICT 2026** as an **oral presentation**. 🎉

## How it works

In a decentralized camera network, each agent sees only part of the scene, and its teammates keep changing their behavior while they learn. [RAC](https://doi.org/10.52202/085713-4943) treats these changes as *contexts*, but it labels a context with the episodic return, which is known only after the episode ends. Belief-RAC infers the context online, from local information only.

At each step, every agent works as follows:

1. **Belief update.** A recurrent network reads the current observation, the previous action and the previous shared reward. Its output is combined with a prior carried over from the last step, giving a belief: a probability for each of the *K* = 10 contexts.
2. **Context values.** One Q-network encodes the local history once. A small hyper-network then produces a separate set of action values for each context.
3. **Uncertainty-adaptive optimism.** The agent mixes two estimates: the average of the context values weighted by the belief, and their maximum over contexts. The maximum gets more weight when the belief is uncertain or has just shifted, and it always keeps a minimum weight.
4. **Action.** The agent takes the action with the highest mixed value, without communicating with its teammates.

The belief needs no context labels. During training, each transition is assigned to one context sampled from the belief, and that context must predict the change in observation and the reward. The belief also learns from the Q-learning loss.

## Citation

```bibtex
@inproceedings{thao2026beliefrac,
  title     = {Belief-Aware Deep Multi-Agent Reinforcement Learning for Decentralized Visual Sensor Networks},
  author    = {{Do Thi Phuong Thao} and {Vu Gia Nam} and {Nguyen Khanh Long} and {Nguyen Minh Loc} and {Nguyen Thi Hanh}},
  booktitle = {Proceedings of the International Symposium on Information and Communication Technology (SOICT)},
  year      = {2026}
}
```

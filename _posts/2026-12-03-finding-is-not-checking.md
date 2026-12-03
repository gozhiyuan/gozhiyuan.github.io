---
layout: post
date: 2026-12-03
title: "Finding Is Not Checking: AI, P vs NP, and the Limits of Computation"
subtitle: "What mathematical breakthroughs tell us about search, verification, and intelligence"
categories: Large-Language-Model
tags: [Blogs, Mathematics, AI]
description: "An illustrated introduction to P versus NP, SAT, ETH, prime numbers, and AI-assisted mathematical discovery."
---

In my [previous article on chess AI]({% post_url 2026-11-13-chess-ai-understanding %}), I described the distance between finding a strong move and explaining why it works. Recent reports of AI-assisted mathematical discoveries have brought me back to a related distinction: finding an answer and checking one.

As someone who works on AI and used to play chess professionally, I find this distinction more interesting than the headlines about machines solving mathematics. It leads to a question computer scientists have been asking for decades.

## Two kinds of easy

Imagine that I give you a hundred shopping vouchers, each with an integer value, and ask whether some subset adds up to exactly $1,501. If I hand you a proposed subset, you can add the numbers and check it. Finding that subset without a hint is a different task.

There are two choices for every voucher: include it or leave it out. That gives us 2¹⁰⁰ possible subsets. We need not enumerate all of them, and dynamic programming can be quite effective when the target amount is small. But its dependence on the numerical target is not necessarily polynomial in the number of bits needed to encode that target.

This distinction matters when we define efficiency. Computer scientists use polynomial time, meaning that the running time is bounded by a polynomial in the input length.

P is the class of decision problems solvable in polynomial time. NP is the class of decision problems for which a yes answer has a polynomial-length certificate that can be verified in polynomial time. P is contained in NP. Whether the containment is strict is the question.

![Two possible relationships between P and NP]({{ '/assets/images/complexity/p-np.svg' | relative_url }})

*The left diagram assumes P ≠ NP; the right assumes equality. Sudoku refers to the generalized, variable-size problem.*

A shortest-path decision problem belongs to P. Generalized Sudoku, subset sum, and 3-SAT are NP-complete. If P differs from NP, these NP-complete problems lie outside P. We do not yet have a proof of that separation.

Notice that NP does not mean non-polynomial. It stands for nondeterministic polynomial time. And verification here has a specific mathematical meaning: checking a certificate for a yes instance, not judging whether an explanation sounds persuasive.

## A problem that can stand in for many others

Consider three Boolean variables, x, y and z. Each is either true or false. Suppose I ask whether the following expression can be made true:

$$
(x\lor y\lor \neg z)\land(\neg x\lor y\lor z).
$$

Setting x and y to true and z to false satisfies both clauses. Checking that assignment requires little work. For a large formula, finding an assignment may be much harder.

This is the idea behind 3-SAT: a conjunction of clauses with three literals per clause. Its decision question is whether any assignment satisfies the formula.

What makes 3-SAT important is not simply that it can be difficult. Every problem in NP can be transformed into an instance of 3-SAT in polynomial time. This is called a reduction. If we found a polynomial-time algorithm for 3-SAT, those transformations would give polynomial-time algorithms for every problem in NP.

Think of a scheduling problem. Two jobs cannot occupy the same machine at the same time. Each job must be assigned a slot. Those requirements can be expressed as Boolean constraints. With suitable encodings, we can translate between satisfiability and many other combinatorial problems.

This is why one algorithm could matter far beyond the problem for which it was designed. The translation itself must be efficient, however, and its overhead can matter enormously in practice.

The [Clay Mathematics Institute's description of P versus NP](https://www.claymath.org/millennium/p-vs-np/) provides the formal background.

## What happened to the Exponential Time Hypothesis?

Recent reports about OpenAI and Anthropic concern a more specific conjecture, the Exponential Time Hypothesis, or ETH.

ETH says that 3-SAT cannot be solved in subexponential time in the number of variables. In standard notation, it rules out a running time of $2^{o(n)}$ up to polynomial input-size factors.

[OpenAI's October 25 preprint](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026) claims to refute ETH. The reported results deserve careful scrutiny, including the correspondence between their formal statements and the conventional complexity-theoretic claim.

![Schematic comparison of polynomial, subexponential and exponential growth]({{ '/assets/images/complexity/growth.svg' | relative_url }})

*Illustrative growth curves, not measured performance or the exact complexity of the reported algorithms.*

There is an important distinction between a subexponential algorithm and a polynomial one. For example, $2^{\sqrt n}$ grows more slowly than $2^{cn}$ for every positive constant c, but eventually faster than any fixed polynomial.

If ETH holds, P cannot equal NP. If ETH fails, P might still differ from NP. A faster algorithm can change our understanding of the difficulty of a problem without eliminating that difficulty.

Many lower bounds in fine-grained complexity are conditional on ETH or stronger assumptions such as SETH. Refuting the assumption would require reconsidering those conclusions. It would not invalidate the correctness of binary search trees, the comparison-sorting lower bound, or the reductions establishing NP-completeness. Those results have their own proofs.

And asymptotic improvement does not necessarily mean practical improvement. A new algorithm may become faster only at input sizes that are far beyond anything we can process.

## A different question about prime numbers

The Riemann hypothesis is another famous problem, but it concerns a different kind of mathematical structure.

Prime numbers are easy to recognize in small examples. Their distribution becomes less obvious as we look at larger intervals.

![Prime numbers highlighted among the integers from one to one hundred]({{ '/assets/images/complexity/primes.svg' | relative_url }})

The prime number theorem tells us that the number of primes up to x, denoted by $\pi(x)$, is asymptotic to $x/\log x$. The Riemann hypothesis would give much tighter control over the error in approximations to that count.

Riemann connected this distribution to the zeros of the zeta function. For complex s with real part greater than one, the function is defined by

$$
\zeta(s)=\sum_{n=1}^{\infty}n^{-s}.
$$

It extends analytically beyond that region, apart from a pole at one. The hypothesis states that every nontrivial zero has real part one half. See the [Clay Mathematics Institute's account](https://www.claymath.org/millennium/riemann-hypothesis/).

Recent reports of an AI-assisted proof are especially interesting in the context of formal verification. I would distinguish a reported proof, a successful check of its formal statement, and the mathematical community's assessment of what has actually been established. I would not infer from the headlines alone that all three stages are complete.

Nor is the Riemann hypothesis itself an example of an NP-complete decision problem. It is a statement about infinitely many zeros. A finite formal proof, once supplied, may be mechanically checked; that is not the same as having a polynomial-time procedure for finding proofs of arbitrary mathematical statements.

## Would cryptography collapse?

Suppose I multiply two primes:

$$
53\times61=3233.
$$

The multiplication is straightforward. Recovering the two primes from their product is a different task. With sufficiently large, appropriately chosen primes, the best known classical factoring methods are computationally expensive.

RSA exploits this asymmetry. The product is public, while knowing its prime factors allows one to reconstruct the private key from the public parameters.

But factoring is not known to be NP-complete. An efficient factoring algorithm would threaten RSA without establishing P = NP. Proving the Riemann hypothesis would not by itself give us such an algorithm either.

Conversely, P = NP would imply polynomial-time methods for finding witnesses to efficiently verifiable relations, undermining the asymptotic assumptions behind conventional computational one-way functions, including those used in post-quantum cryptography. Practical consequences would still depend on the actual algorithms and their costs. Information-theoretic security is a separate matter.

This is why I am cautious about treating a complexity-theory result as an immediate announcement that online banking is no longer secure.

## Why AI is particularly interesting here

The recent mathematical work reminds me of the architecture I have been experimenting with in chess. A model proposes something, an external system checks it, and the result guides the next attempt.

![Proposal, verification and feedback loop]({{ '/assets/images/complexity/loop.svg' | relative_url }})

In formal mathematics, a proof assistant such as [Lean](https://lean-lang.org/faq/) can check a proof object against a precise statement and its assumptions. A language model can propose lemmas, search for tactics, or revise a failed argument. This creates a feedback loop in which progress does not depend entirely on a human evaluating each attempt.

The verifier does not make the search easy. Finding a proof can require substantial computation, and checking a very large proof can also be expensive. The formalization must express the intended mathematical claim.

Still, the feedback is unusually useful. In reinforcement learning with verifiable rewards, a system can receive a signal about whether its output meets a defined criterion. This is a meaningful advantage over tasks where correctness depends on incomplete observations or subjective judgment.

I would not describe a system that discovers a new algorithm as merely a verifier. It has done genuine constructive work. My question is how much of its capability comes from learned search, how much from the formal environment, and whether the ideas it finds can be transferred to a setting with a less accommodating checker.

## What I still find difficult to equate

My intuition remains that P is not equal to NP. I have no proof of that, and the success or failure of today's AI systems cannot settle the conjecture.

Even if P were equal to NP, it would not follow that every mathematical truth is efficiently discoverable, that chess is solved, or that intelligence is reducible to a verification procedure. Those claims involve different computational and philosophical questions.

What interests me about the recent developments is the possibility of discovering results that people would not have found on their own. That is a substantial achievement. But I still want to know why a result works, which assumptions it depends on, and whether its central idea survives a change in the problem.

As a chess player, I wanted a coach who could help me recognize an idea in the next game, not simply tell me which move was best in the last one. As someone working on AI, I find myself asking a similar question about mathematics.

Finding a result, checking it, and turning it into understanding are related achievements. I am excited by progress in the first two, and I am not yet ready to treat them as the whole of the third.

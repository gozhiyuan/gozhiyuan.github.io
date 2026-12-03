---
layout: post
date: 2026-12-03
title: "Finding Is Not Checking: AI, P vs NP, and the Limits of Computation"
subtitle: "What mathematical breakthroughs tell us about search, verification, and intelligence"
categories: Large-Language-Model
tags: [Blogs, Mathematics, AI]
description: "An illustrated introduction to P versus NP, SAT, ETH, prime numbers, and AI-assisted mathematical discovery."
---

In my [previous article on chess AI]({% post_url 2026-11-13-chess-ai-understanding %}), we explored the distinction between finding the right move and understanding why it is right. One of the central arguments was that AI is particularly powerful in domains where the quality of a solution can be reliably verified. A model can propose an answer, receive feedback from a checker, and use that feedback to guide its search.

Mathematics offers another setting in which to examine this idea.

Over the past few weeks, OpenAI and Anthropic have reported several remarkable results in mathematics and computational complexity, including claimed refutations of the Exponential Time Hypothesis (ETH). A claimed proof of the Riemann hypothesis has also attracted considerable attention. Meanwhile, rumors have circulated that AI might be approaching a solution to P versus NP, or even finding new ways to break RSA encryption.

Behind these seemingly different developments lies a common question: what is the relationship between finding a solution and verifying one?

This is not merely a question about the capabilities of today's AI models. It is also at the heart of one of the most fundamental problems in computer science: P versus NP.

## A rather unusual autumn for mathematics

- **October 25–26:** OpenAI published [The Exponential Time Hypothesis is False](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026), and Anthropic reported a separate result. At the center of these claims is 3-SAT (three-literal Boolean satisfiability): given a collection of logical constraints, can we find an assignment that satisfies all of them? Both results claim subexponential algorithms for satisfiability, challenging ETH's proposed exponential-time barrier for 3-SAT. Because 3-SAT is NP-complete, the implications extend beyond logic puzzles to combinatorial optimization, including scheduling and resource allocation. A subexponential algorithm, however, does not establish P = NP. The results remain subject to scrutiny; [TechCrunch's October 27 report](https://techcrunch.com/2026/10/27/frontier-ai-labs-say-their-models-refuted-the-exponential-time-hypothesis-what-does-that-mean/) describes the examination effort.
- **November 20:** Levent Alpöge announced a claimed proof of the Riemann hypothesis developed with Claude. [Nature reported](https://www.nature.com/articles/d41586-026-03812-7) that a separate human-written proof claim appeared the same day. Independent formal checks of the AI-assisted proof subsequently passed, according to [this December 1 review](https://papex.org/blog/ai-math-claims-november-2026-what-was-checked).
- **November 23–24:** Both labs reported results separating VP and VNP, algebraic analogues of P and NP. These concern arithmetic circuits, not the original Boolean P versus NP problem.
- **Late November:** Rumors circulated about efficient integer factoring and other cryptanalytic breakthroughs. [Le Monde's December 1 reporting](https://www.lemonde.fr/en/science/article/2026/12/01/why-breakthroughs-in-ai-cryptography-spark-fears-over-the-security-of-banking-and-online-transactions_6792304_10.html) describes the concerns, but no public result I have seen establishes a practical break of modern RSA.

The first and third developments concern the complexity of computation. The second concerns the distribution of prime numbers. The last concerns the practical security of algorithms built on computational difficulty. They are related, but none automatically implies the others.

To understand what these developments would mean, it helps to unpack the underlying problems: P versus NP, Boolean satisfiability, the Exponential Time Hypothesis, the Riemann hypothesis, and the computational assumptions behind RSA. We can start with the distinction that connects most directly to verification.

## What is P vs NP?

P versus NP is a fundamental open problem in computer science. In its simplest form, it asks whether every decision problem for which a proposed yes answer can be checked efficiently can also be solved efficiently. The question is not whether computers can eventually find an answer, but how the computational effort grows as the problem gets larger.

Imagine that I give you a hundred shopping vouchers, each with an integer value, and ask whether some subset adds up to exactly $1,501. If I hand you a proposed subset, you can add the numbers and check it. Finding that subset without a hint is a different task.

There are two choices for every voucher: include it or leave it out. That gives us 2¹⁰⁰ possible subsets. We need not enumerate all of them, and dynamic programming can be quite effective when the target amount is small. But its dependence on the numerical target is not necessarily polynomial in the number of bits needed to encode that target.

This distinction matters when we define efficiency. Computer scientists use polynomial time, meaning that the running time is bounded by a polynomial in the input length.

P is the class of decision problems solvable in polynomial time. NP is the class of decision problems for which a yes answer has a polynomial-length certificate that can be verified in polynomial time. P is contained in NP. Whether the containment is strict is the question.

![Two possible relationships between P and NP]({{ '/assets/images/complexity/p-np.svg' | relative_url }})

*The left diagram assumes P ≠ NP; the right assumes equality. Sudoku refers to the generalized, variable-size problem.*

A shortest-path decision problem belongs to P. Generalized Sudoku, subset sum, and 3-SAT are NP-complete. If P differs from NP, these NP-complete problems lie outside P. We do not yet have a proof of that separation.

Notice that NP does not mean non-polynomial. It stands for nondeterministic polynomial time. And verification here has a specific mathematical meaning: checking a certificate for a yes instance, not judging whether an explanation sounds persuasive.

## What is SAT, and why does it matter?

Boolean satisfiability (SAT) is the problem of determining whether a logical formula can be made true by assigning true or false to its variables. It is the decision problem underlying the October ETH claims. A particularly important version, 3-SAT, restricts each clause to three literals (variables or their negations). To see what that means, consider a small example.

Consider three Boolean variables, x, y and z. Each is either true or false. Suppose I ask whether the following expression can be made true:

$$
(x\lor y\lor \neg z)\land(\neg x\lor y\lor z).
$$

Setting x and y to true and z to false satisfies both clauses. Checking that assignment requires little work. For a large formula, finding an assignment may be much harder.

This is the idea behind 3-SAT: a conjunction of clauses with three literals per clause. Its decision question is whether any assignment satisfies the formula.

What makes 3-SAT important is not simply that it can be difficult. Every problem in NP can be transformed into an instance of 3-SAT in polynomial time. This is called a reduction. If we found a polynomial-time algorithm for 3-SAT, those transformations would give polynomial-time algorithms for every problem in NP.

### From SAT to real-world optimization

To understand why a breakthrough in SAT could matter beyond mathematics, consider hospital scheduling. Suppose a hospital needs to schedule eight surgeries across three operating rooms. Each surgery has a duration, a surgeon, and specific equipment and staffing requirements.

The first step is to decide what the schedule must satisfy and what we would like it to achieve.

| Hard constraints (mandatory) | Soft constraints and objectives (trade-offs) |
| --- | --- |
| No overlapping surgeries in the same room | Minimize overtime |
| No surgeon in two rooms simultaneously | Minimize idle time |
| Required equipment and staff must be available | Accommodate scheduling preferences |

A mathematical model translates these requirements into decision variables, constraints, and an objective function. For example, a binary variable $x_{s,r,t}$ equals one if surgery s starts in room r at time t, and zero otherwise. Each surgery must start exactly once. Constraints prevent overlapping assignments and enforce resource availability.

With 100 surgeries, 20 rooms, and 48 possible start times, this particular encoding could introduce 96,000 binary variables before eliminating impossible assignments.

We might minimize a weighted combination of overtime hours O, internal idle hours I, and preference violations V:

$$
\min (10O+5I+2V).
$$

The weights are illustrative; they represent decisions about the relative importance of competing goals.

![Optimization workflow from inputs and constraints to mathematical model, solver and verification]({{ '/assets/images/complexity/optimization-workflow.svg' | relative_url }})

Once the model is defined, we pass it to an optimization solver such as Gurobi, CPLEX, or [Google OR-Tools](https://developers.google.com/optimization). Mixed-integer programming (MILP) and constraint programming are common approaches. Ordinary continuous linear programming already admits polynomial-time algorithms; it is the discrete decisions in general integer and combinatorial optimization that introduce the difficulty discussed here.

The solver's task is not simply to evaluate the objective function. It must determine which combination of decisions produces the best feasible outcome. Modern solvers use techniques such as branch and bound, cutting planes, constraint propagation, and heuristics to explore this space without enumerating every possible solution.

![Illustrative search tree showing conflicts, a feasible incumbent and pruning by a lower bound]({{ '/assets/images/complexity/optimization-search.svg' | relative_url }})

For example, if we already have a feasible schedule with cost 32 and can establish that every schedule in a branch costs at least 40, we can discard that branch. Different solvers combine different techniques to obtain good solutions and bounds.

Now compare two candidate schedules. Assume surgeries A, B and G share a surgeon; C, D and H share another; and E and F share a third. Both schedules satisfy the simplified room and surgeon constraints.

![Two feasible schedules with different completion times and internal idle hours]({{ '/assets/images/complexity/optimization-schedules.svg' | relative_url }})

Schedule B finishes an hour earlier and eliminates four hours of gaps between surgeries. Given a proposed schedule, checking its constraints and calculating its objective value are relatively straightforward. Finding the best schedule among all possible schedules is a different problem. Even establishing that a feasible schedule is globally optimal may require considerable additional computation. A solver may return a feasible incumbent and a bound rather than a proven optimum when its time limit expires.

This brings us back to SAT.

Instead of asking directly for the optimal schedule, we could ask a yes-or-no question: does there exist a feasible schedule whose total cost is no greater than K?

For suitably encoded combinatorial optimization problems with bounded integer objectives, this is a decision problem that can be translated into satisfiability. We could first ask whether a schedule exists with a cost of at most 100, then 50, then 25. By adjusting the threshold according to the answers, we can progressively narrow the range containing the optimal objective value.

![Repeated satisfiability queries narrow the integer objective threshold to 32]({{ '/assets/images/complexity/optimization-sat.svg' | relative_url }})

In this hypothetical example, a yes answer at 32 and a no answer at 31 establish the optimal integer cost. A satisfying assignment supplies a corresponding schedule. The no answer must be established by a correct decision procedure, not simply by a search timing out.

This is not merely a theoretical connection. Google's [CP-SAT solver](https://developers.google.com/optimization/cp/cp_solver) already incorporates SAT-solving techniques into a broader constraint optimization framework.

If a practical polynomial-time algorithm for 3-SAT were discovered, the implications could extend to scheduling, logistics, resource allocation, manufacturing, and many other applications of combinatorial optimization.

Would we still need optimization solvers? Certainly. We would still need to describe the problem, encode its constraints, define the objective, and recover a usable solution. What could change dramatically is the computational machinery underneath the solver. Problems for which we currently spend hours searching for a sufficiently good solution might become problems for which we can efficiently obtain a global optimum.

But this possibility depends on more than a theoretical improvement in running time. A subexponential algorithm is not necessarily a polynomial-time algorithm, and a polynomial-time algorithm is not necessarily practical. Encoding overhead, constants, and the structure of real instances all matter. Nor does faster computation resolve uncertainty in surgery durations or decide which objectives a hospital ought to prioritize.

This is precisely why the recent claims about the Exponential Time Hypothesis deserve a closer look. What kind of computational barrier has actually been challenged, and how much of that barrier remains?

The [Clay Mathematics Institute's description of P versus NP](https://www.claymath.org/millennium/p-vs-np/) provides the formal background.

## What is the Exponential Time Hypothesis (ETH)?

The Exponential Time Hypothesis (ETH) is a conjecture about how much computational effort is needed to solve 3-SAT in the worst case. Whereas P versus NP asks whether polynomial-time algorithms exist, ETH proposes a stronger barrier: even subexponential time is unattainable for 3-SAT. This is the conjecture at issue in the October reports about OpenAI and Anthropic.

ETH says that 3-SAT cannot be solved in subexponential time in the number of variables. In standard notation, it rules out a running time of $2^{o(n)}$ up to polynomial input-size factors.

[OpenAI's October 25 preprint](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026) claims to refute ETH. Its claimed running time for fixed clause width is polynomial in the formula size times $2^{n/(\\log n)^{1/2+o(1)}}$. This is the missing link between the October headlines and the speculation about P versus NP: an assumed exponential barrier may have fallen, but the proposed algorithm is still not polynomial. The reported results deserve careful scrutiny, including the correspondence between their formal statements and the conventional complexity-theoretic claim.

![Schematic comparison of polynomial, subexponential and exponential growth]({{ '/assets/images/complexity/growth.svg' | relative_url }})

*Illustrative growth curves, not measured performance or the exact complexity of the reported algorithms.*

There is an important distinction between a subexponential algorithm and a polynomial one. For example, $2^{\sqrt n}$ grows more slowly than $2^{cn}$ for every positive constant c, but eventually faster than any fixed polynomial.

If ETH holds, P cannot equal NP. If ETH fails, P might still differ from NP. A faster algorithm can change our understanding of the difficulty of a problem without eliminating that difficulty.

Many lower bounds in fine-grained complexity are conditional on ETH or stronger assumptions such as SETH. Refuting the assumption would require reconsidering those conclusions. It would not invalidate the correctness of binary search trees, the comparison-sorting lower bound, or the reductions establishing NP-completeness. Those results have their own proofs.

And asymptotic improvement does not necessarily mean practical improvement. A new algorithm may become faster only at input sizes that are far beyond anything we can process.

## What is the Riemann hypothesis?

The Riemann hypothesis, proposed by Bernhard Riemann in 1859, is a conjecture in number theory about the zeros of a mathematical function called the Riemann zeta function. Its importance comes from the connection between those zeros and the distribution of prime numbers. Unlike P versus NP or ETH, it is not directly a conjecture about the running time of algorithms.

A prime number is an integer greater than one that is divisible only by one and itself. The primes begin 2, 3, 5, 7, 11, 13, and so on. There are infinitely many of them, but their spacing is irregular. How accurately can we describe the number of primes below a given threshold? This is where the Riemann hypothesis enters the picture.

![Prime numbers highlighted among the integers from one to one hundred]({{ '/assets/images/complexity/primes.svg' | relative_url }})

The prime number theorem tells us that the number of primes up to x, denoted by $\pi(x)$, is asymptotic to $x/\log x$. The Riemann hypothesis would give much tighter control over the error in approximations to that count.

Riemann connected this distribution to the zeros of the zeta function. For complex s with real part greater than one, the function is defined by

$$
\zeta(s)=\sum_{n=1}^{\infty}n^{-s}.
$$

It extends analytically beyond that region, apart from a pole at one. The hypothesis states that every nontrivial zero has real part one half. See the [Clay Mathematics Institute's account](https://www.claymath.org/millennium/riemann-hypothesis/).

Recent reports of an AI-assisted proof are especially interesting in the context of formal verification. I would distinguish a reported proof, a successful check of its formal statement, and the mathematical community's assessment of what has actually been established. I would not infer from the headlines alone that all three stages are complete.

Nor is the Riemann hypothesis itself an example of an NP-complete decision problem. It is a statement about infinitely many zeros. A finite formal proof, once supplied, may be mechanically checked; that is not the same as having a polynomial-time procedure for finding proofs of arbitrary mathematical statements.

## RSA encryption and the difficulty of factoring

RSA, named after Ron Rivest, Adi Shamir, and Leonard Adleman, is a public-key cryptographic system introduced in the 1970s. Unlike symmetric cryptography, which uses a shared secret key, public-key cryptography uses a public key and a corresponding private key. RSA can be used for encryption and digital signatures; in modern systems, bulk data is typically encrypted using symmetric algorithms instead.

The mathematical idea behind RSA relies on an asymmetry: multiplying two large primes is computationally easy, while recovering those primes from their product is believed to be difficult for classical computers. This is why the rumors about factoring matter. Suppose I multiply two primes:

$$
53\times61=3233.
$$

The multiplication is straightforward. Recovering the two primes from their product is a different task. With sufficiently large, appropriately chosen primes, the best known classical factoring methods are computationally expensive.

RSA exploits this asymmetry. The product is public, while knowing its prime factors allows one to reconstruct the private key from the public parameters.

But factoring is not known to be NP-complete. An efficient factoring algorithm would threaten RSA without establishing P = NP. Proving the Riemann hypothesis would not by itself give us such an algorithm either.

Conversely, P = NP would imply polynomial-time methods for finding witnesses to efficiently verifiable relations, undermining the asymptotic assumptions behind conventional computational one-way functions, including those used in post-quantum cryptography. Practical consequences would still depend on the actual algorithms and their costs. Information-theoretic security is a separate matter.

This is why I am cautious about treating a complexity-theory result as an immediate announcement that online banking is no longer secure.

## The common thread: search with a verifier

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

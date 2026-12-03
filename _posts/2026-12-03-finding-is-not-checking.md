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

Over the past few weeks, OpenAI and Anthropic have reported several potentially significant results in mathematics and computational complexity, including claimed refutations of the Exponential Time Hypothesis (ETH). A claimed proof of the Riemann hypothesis has also attracted considerable attention. Meanwhile, rumors have circulated that AI might be approaching a solution to P versus NP, or even finding new ways to break RSA encryption.

Behind these seemingly different developments lies a common question: what is the relationship between finding a solution and verifying one?

This is not merely a question about the capabilities of today's AI models. It is also at the heart of one of the most fundamental problems in computer science: P versus NP.

## A rather unusual autumn for mathematics

As of December 3, 2026, these stories have very different levels of evidential support. A public manuscript, a machine-checked formal statement, independent expert examination, and completed peer review are not interchangeable.

- **October 25–27 — SAT and ETH (public preprints; expert scrutiny ongoing):** OpenAI published [The Exponential Time Hypothesis is False](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026), and Anthropic released a separate claimed subexponential algorithm for 3-SAT. Both claim algorithms for counting satisfying assignments, which would also decide satisfiability and refute ETH. OpenAI's independent examination involves Russell Impagliazzo, Ramamohan Paturi, and MIT's Ryan Williams; their participation is not certification. The reported Lean formalization covers a weaker running-time bound than OpenAI's strongest manuscript result, still sufficient for the claimed ETH refutation. [A review of the releases and their scope](https://stanfordtechreview.com/articles/openai-anthropic-exponential-time-hypothesis-false) explains these distinctions. I have not found confirmation of completed formal peer review.
- **November 20 — Riemann hypothesis (public proof claim):** Levent Alpöge announced a claimed proof developed with Claude, as [reported by Nature](https://www.nature.com/articles/d41586-026-03812-7). [Subsequent reporting](https://papex.org/blog/ai-math-claims-november-2026-what-was-checked) describes formal checks, but their scope and the mathematical interpretation must be distinguished from completed peer review and broad acceptance.
- **November 23–24 — VP versus VNP (public research claims):** Both labs reported results concerning the separation of these algebraic complexity classes. These are not the original Boolean P versus NP problem. Speculation on social media that P = NP has been established remains unconfirmed; I have not found a credible public proof of that claim.
- **Late November — RSA (unconfirmed speculation):** Computer scientist Scott Aaronson discussed reports of possible cryptanalytic advances at frontier AI labs, while rumors of fast classical factoring and an RSA-2048 break circulated online. No public evidence I have found establishes such a practical break. [Contemporary reporting](https://www.lemonde.fr/en/science/article/2026/12/01/why-breakthroughs-in-ai-cryptography-spark-fears-over-the-security-of-banking-and-online-transactions_6792304_10.html) distinguishes these rumors from documented research.
- **November 30 — lattice cryptography (public papers):** The Cryptography Incident Review Group (CIRG), an independent group of cryptographers from academia and industry, addressed research shared by Anthropic. Anthropic released four papers concerning lattice cryptography, a foundation of several post-quantum cryptographic schemes. [AP reporting](https://apnews.com/article/88c9148acb39fb23fc344f0f53cd1596) describes the theoretical advances and the absence of an immediate practical attack. The existence of the group is not evidence that RSA has been broken.

These stories span complexity theory, number theory, and cryptography. Some involve public mathematical arguments that can be examined; others are still speculation. The distinction is central to an article about verification.

To understand what these developments would mean, it helps to unpack the underlying problems: P versus NP, Boolean satisfiability, the Exponential Time Hypothesis, the Riemann hypothesis, and the computational assumptions behind RSA. We can start with the distinction that connects most directly to verification.

## What is P vs NP?

P versus NP is a fundamental open problem in computer science. In its simplest form, it asks whether every decision problem for which a proposed yes answer can be checked efficiently can also be solved efficiently. The question is not whether computers can eventually find an answer, but how the computational effort grows as the problem gets larger.

Imagine that I give you a hundred shopping vouchers, each with a positive integer value, and ask whether some subset adds up to exactly $1,501. If I hand you a proposed subset, you can add the numbers and check it. Finding that subset without a hint is a different task.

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

This is an instance of 3-SAT: a conjunction of clauses with three literals per clause. Its decision question is whether any assignment satisfies the formula.

What makes 3-SAT important is not simply that it can be difficult. Every problem in NP can be transformed into an instance of 3-SAT in polynomial time. This is called a reduction. If we found a polynomial-time algorithm for 3-SAT, those transformations would give polynomial-time algorithms for every problem in NP.

SAT is already used in hardware verification, planning, and constraint optimization. A faster general-purpose SAT algorithm could therefore matter well beyond Boolean formulas.

The [Clay Mathematics Institute's description of P versus NP](https://www.claymath.org/millennium/p-vs-np/) provides the formal background.

## What is the Exponential Time Hypothesis (ETH)?

The Exponential Time Hypothesis (ETH) is a conjecture about how much computational effort is needed to solve 3-SAT in the worst case. Whereas P versus NP asks whether polynomial-time algorithms exist, ETH proposes a stronger barrier: even subexponential time is unattainable for 3-SAT. This is the conjecture at issue in the October reports about OpenAI and Anthropic.

ETH says that 3-SAT cannot be solved in subexponential time in the number of variables. In standard notation, it rules out a running time of $2^{o(n)}$ up to polynomial input-size factors.

[OpenAI's October 25 preprint](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026) claims to refute ETH. For a formula with n variables and m clauses and fixed clause width, its abstract claims an exact counting algorithm using polynomial space and running in time polynomial in n and m times $2^{n/(\\log n)^{1/2+o(1)}}$. This is the missing link between the October headlines and the speculation about P versus NP: an assumed exponential barrier may have fallen, but the proposed algorithm is still not polynomial. The reported results deserve careful scrutiny, including the correspondence between their formal statements and the conventional complexity-theoretic claim.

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

RSA exploits this asymmetry. The modulus and public exponent are public; knowing the prime factors allows one to reconstruct a corresponding private exponent. Factoring is sufficient to break RSA, although general RSA inversion is not known to be equivalent to factoring.

But factoring is not known to be NP-complete. An efficient factoring algorithm would threaten RSA without establishing P = NP. Proving the Riemann hypothesis would not by itself give us such an algorithm either.

Conversely, P = NP would imply polynomial-time methods for finding witnesses to efficiently verifiable relations, undermining the asymptotic assumptions behind conventional computational one-way functions, including those used in post-quantum cryptography. Practical consequences would still depend on the actual algorithms and their costs. Information-theoretic security is a separate matter. Conversely, P ≠ NP alone would not guarantee cryptographic security: worst-case hardness is not the same as hardness on the instances generated by a cryptosystem.

This is why I am cautious about treating a complexity-theory result as an immediate announcement that online banking is no longer secure.

## What would a faster SAT solver actually change?

Consider a hospital trying to schedule its operating rooms. What would a faster SAT algorithm actually change? Suppose a hospital needs to schedule eight surgeries across three operating rooms. Each surgery has a duration, a surgeon, and specific equipment and staffing requirements.

The first step is to decide what the schedule must satisfy and what we would like it to achieve.

| Hard constraints (mandatory) | Soft constraints and objectives (trade-offs) |
| --- | --- |
| No overlapping surgeries in the same room | Minimize overtime |
| No surgeon in two rooms simultaneously | Minimize idle time |
| Required equipment and staff must be available | Accommodate scheduling preferences |

A mathematical model translates these requirements into decision variables, constraints, and an objective function. For example, a binary variable $x_{s,r,t}$ equals one if surgery s starts in room r at time t, and zero otherwise. Each surgery must start exactly once. Constraints prevent overlapping assignments and enforce resource availability.

With 100 surgeries, 20 rooms, and 48 possible start times, this particular encoding could introduce 96,000 binary variables before eliminating impossible assignments.

We might minimize a weighted combination of overtime hours O, internal idle hours I, and preference violations V:

$
\min (10O+5I+2V).
$

The weights are illustrative; they represent decisions about the relative importance of competing goals.

![Optimization workflow from inputs and constraints to mathematical model, solver and verification]({{ '/assets/images/complexity/optimization-workflow.svg' | relative_url }})

Once the model is defined, we pass it to an optimization solver such as Gurobi, CPLEX, or [Google OR-Tools](https://developers.google.com/optimization). Mixed-integer programming (MILP) and constraint programming are common approaches. Ordinary continuous linear programming already admits polynomial-time algorithms; it is the discrete decisions in general integer and combinatorial optimization that introduce the difficulty discussed here.

The solver's task is not simply to evaluate the objective function. It must determine which combination of decisions produces the best feasible outcome. Modern solvers use techniques such as branch and bound, cutting planes, constraint propagation, and heuristics to explore this space without enumerating every possible solution.

![Illustrative search tree showing conflicts, a feasible incumbent and pruning by a lower bound]({{ '/assets/images/complexity/optimization-search.svg' | relative_url }})

For example, if we already have a feasible schedule with cost 32 and can establish that every schedule in a branch costs at least 40, we can discard that branch. Different solvers combine different techniques to obtain good solutions and bounds.

Now compare two candidate schedules. Assume surgeries A, B and G share a surgeon; C, D and H share another; and E and F share a third. Both schedules satisfy the simplified room and surgeon constraints, assuming equipment and staff are available and turnover time is ignored. The example compares internal gaps, not the full weighted objective.

![Two feasible schedules with different completion times and internal idle hours]({{ '/assets/images/complexity/optimization-schedules.svg' | relative_url }})

Schedule B finishes an hour earlier and eliminates four hours of gaps between surgeries (two in OR 1, one in OR 2, and one in OR 3). Given a proposed schedule, checking its constraints and calculating its objective value are relatively straightforward. Finding the best schedule among all possible schedules is a different problem. Even establishing that a feasible schedule is globally optimal may require considerable additional computation. A solver may return a feasible incumbent and a bound rather than a proven optimum when its time limit expires.

This brings us back to SAT.

Instead of asking directly for the optimal schedule, we could ask a yes-or-no question: does there exist a feasible schedule whose total cost is no greater than K?

For suitably encoded combinatorial optimization problems with bounded integer objectives, this is a decision problem that can be translated into satisfiability. We could first ask whether a schedule exists with a cost of at most 100, then 50, then 25. By adjusting the threshold according to the answers, we can progressively narrow the range containing the optimal objective value.

![Repeated satisfiability queries narrow the integer objective threshold to 32]({{ '/assets/images/complexity/optimization-sat.svg' | relative_url }})

These threshold queries are a separate hypothetical integer-cost example, not objective values computed from the two schedules above. A yes answer at 32 and a no answer at 31 establish the optimal integer cost. A satisfying assignment supplies a corresponding schedule. The no answer must be established by a correct decision procedure, not simply by a search timing out.

This is not merely a theoretical connection. Google's [CP-SAT solver](https://developers.google.com/optimization/cp/cp_solver) already incorporates SAT-solving techniques into a broader constraint optimization framework.

If a practical polynomial-time algorithm for 3-SAT were discovered, the implications could extend to scheduling, logistics, resource allocation, manufacturing, and many other applications of combinatorial optimization.

Would we still need optimization solvers? Certainly. We would still need to describe the problem, encode its constraints, define the objective, and recover a usable solution. What could change dramatically is the computational machinery underneath the solver. Problems for which we currently spend hours searching for a sufficiently good solution might become problems for which we can efficiently obtain a global optimum.

But this possibility depends on more than a theoretical improvement in running time. A subexponential algorithm is not necessarily a polynomial-time algorithm, and a polynomial-time algorithm is not necessarily practical. Encoding overhead, constants, and the structure of real instances all matter. Nor does faster computation resolve uncertainty in surgery durations or decide which objectives a hospital ought to prioritize.



## Why AI is particularly good at these problems

There is something curious about the relationship between scheduling and RSA. In one case, we spend considerable effort trying to make a search faster. In the other, we build a security system around the hope that a particular search stays difficult.

The Riemann hypothesis is different again. A proof would tell us something profound about prime numbers, but it would not necessarily give us a faster way to factor an integer. And an improvement in SAT might change the algorithms we use for scheduling, hardware verification, or planning without settling P versus NP.

What brings these problems together for me is the role of verification.

![Proposal, verification and feedback loop]({{ '/assets/images/complexity/loop.svg' | relative_url }})

Think about the chess engine from my previous article. It can examine a continuation and use what it learns to decide where to search next. A scheduling solver does something similar with constraints and bounds. With formal mathematics, a language model can propose a lemma or a proof tactic and ask a system such as [Lean](https://lean-lang.org/faq/) whether the resulting proof is valid.

This is a particularly attractive environment for reinforcement learning with verifiable rewards (RLVR). The model can try something, get feedback, and try again. We do not need a person to read every candidate proof or inspect every proposed schedule.

But there is a difference between learning to search more effectively and discovering a new algorithm. An AI that helps a solver find a good schedule in ten minutes instead of an hour is already useful. An AI that discovers an algorithm with a better worst-case complexity has done something else: it has changed our knowledge of the problem itself.

Neither achievement requires P = NP. Chess engines became stronger than any human without solving chess. I can imagine a similar future for many optimization problems, where AI makes the instances we actually care about much easier to solve even if the worst-case complexity remains unchanged.

And a verifier is not always answering the question we think it is. Checking a schedule's cost does not establish that no cheaper schedule exists. Checking a formal proof establishes a result relative to its formal statement and assumptions. A chess engine's evaluation is not necessarily a proof of optimal play. These distinctions matter when we talk about what AI has discovered.

## What happens after we find the answer?

My intuition is still that P is not equal to NP. I have no proof, of course. But I do not think the success of AI at finding mathematical proofs is a particularly good reason to expect the conjecture to go the other way.

What I find more interesting is what happens when an AI produces a proof that people have difficulty understanding. If the proof is correct, the system has achieved something substantial. It would be unfair to describe that as merely checking an answer. The checker did not construct the argument.

Can the model also tell us which idea made the proof work? Can it explain why a weaker assumption is insufficient, or use the same idea to solve a different problem?

Those questions remind me of the hospital scheduling example. A schedule can be perfectly feasible under the rules we gave the solver. Then a surgeon becomes unavailable, or a procedure takes longer than expected. We may have to change the model rather than simply run the same search again. A system that can recognize which assumptions no longer hold would be much more useful than one that keeps producing answers to the old problem.

The difficulty becomes even more apparent in robotics and science. A robot can succeed repeatedly in simulation while the simulation misses something important about the physical world. A mathematical verifier has a precise statement to check; in the physical world, deciding what ought to be checked can itself be a large part of the problem.

I do not see this as a reason to dismiss AI-assisted discovery. Learning to construct successful proofs may also teach a model ideas that generalize. I would like to see how well those ideas survive a change in the problem, rather than judge understanding solely by the number of accepted proofs.

When I started building a chess coach, I already had access to an engine that could find much better moves than I could. What I wanted was to learn something from those moves that I could take into my next game.

As AI becomes better at mathematics, I find myself wanting much the same thing from its discoveries.

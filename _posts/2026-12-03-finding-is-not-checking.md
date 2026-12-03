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

SAT is also used in practical systems for hardware verification, planning, and constraint optimization. We will return to a detailed scheduling example after introducing the remaining mathematical background.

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

## From mathematical breakthroughs to real-world applications

The mathematical background gives us a way to assess the practical significance of these claims. Not every conjecture has the same kind of application, and a proof of a theorem does not necessarily provide a useful algorithm.

| Mathematical topic | Related applications | What a breakthrough could change |
| --- | --- | --- |
| P versus NP | Discrete optimization, automated reasoning, cryptography | The theoretical tractability of efficiently verifiable decision problems |
| SAT and 3-SAT | Hardware and software verification, planning, scheduling | The efficiency of constraint solving and combinatorial search |
| ETH | Algorithm design and fine-grained complexity | Conditional lower bounds on running times |
| Riemann hypothesis | Computational number theory and prime distribution | Error bounds and guarantees for certain number-theoretic computations |
| RSA and factoring | Public-key encryption and digital signatures | The security of RSA if practical factoring becomes efficient |

These connections differ in strength. SAT is already used directly in engineering tools. ETH is primarily a theoretical assumption used to establish conditional complexity bounds. The Riemann hypothesis has consequences for number theory, but its proof alone would not provide a practical RSA attack.

### Case study: hospital scheduling and optimization solvers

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

This is why the distinction between refuting ETH and finding a practical polynomial-time algorithm matters to an engineer. Neither a better asymptotic bound nor a faster SAT solver automatically translates into a faster scheduling system.

### Case study: cryptography and computational difficulty

Scheduling and cryptography illustrate opposite sides of the same engineering question. In scheduling, computational difficulty is an obstacle: we want to find a better solution in less time. In RSA, the difficulty of recovering a private key from public information is part of the security foundation.

A practical factoring breakthrough could require replacing vulnerable RSA deployments, while a practical general-purpose polynomial-time algorithm for NP-complete problems would have much broader implications for computational cryptography. A proof of the Riemann hypothesis or a refutation of ETH alone would not establish either outcome.

The relevant questions are therefore not just whether a mathematical result is correct, but whether it supplies a constructive algorithm, whether that algorithm applies to the problem at hand, and whether it is efficient at realistic input sizes.

### Search, verification, and the limits of computation

We can now return to the question raised at the beginning of this article. What do the reported developments in SAT, ETH, the Riemann hypothesis, and cryptography actually have in common?

They are not different versions of the same mathematical problem. Rather, they expose different aspects of the relationship between constructing a result, checking it, and the computational resources required to do either.

| Problem | What we are trying to find | What we can check |
| --- | --- | --- |
| 3-SAT | A satisfying assignment | Whether every clause is satisfied |
| Scheduling | A feasible schedule with the lowest cost | Feasibility and objective value; optimality requires further evidence |
| ETH | A faster algorithm for 3-SAT | A proof of correctness and the claimed running-time bound |
| Riemann hypothesis | A proof about all nontrivial zeros | A supplied formal proof against the intended statement |
| RSA factoring | The prime factors of a public modulus | Whether their product equals the modulus |

The distinction between these rows matters. Checking a satisfying assignment is not the same as proving that no assignment exists. Checking the cost of a schedule is not the same as proving that no cheaper schedule exists. And checking a proof of a faster algorithm is not the same as running that algorithm on a large instance.

P versus NP gives one precise formulation of the gap between search and verification. ETH asks whether an even stronger computational barrier exists for a particular NP-complete problem. RSA illustrates how a related asymmetry can become a useful engineering assumption. The Riemann hypothesis illustrates a different kind of search: discovering a finite argument that establishes a statement about infinitely many mathematical objects.

### Where AI enters the picture

A conventional optimization solver already uses a form of structured search and feedback. It generates candidate solutions, propagates constraints, learns from conflicts, and uses bounds to discard parts of the search space. A language model coupled to a verifier introduces another way to guide that search.

![Proposal, verification and feedback loop]({{ '/assets/images/complexity/loop.svg' | relative_url }})

Consider three applications of this architecture:

- In chess, a model proposes a move or a variation. Legal moves can be checked exactly, while an engine provides an evaluation that is generally not a proof of optimal play.
- In scheduling, a model proposes an assignment or a search strategy. A solver can check feasibility, calculate cost, and potentially establish bounds on the optimum.
- In mathematics, a model proposes a lemma, a proof tactic, or an algorithm. A proof assistant such as [Lean](https://lean-lang.org/faq/) can check a formal proof against a precise statement and its assumptions.

The model does not need to replace the checker. Its value may lie in proposing candidates that are more promising than those generated by a conventional search strategy. In reinforcement learning with verifiable rewards (RLVR), the result of checking a candidate can also become a training signal, allowing the model to improve its future proposals.

This suggests two distinct ways AI could improve optimization. It could learn to solve existing instances more efficiently, for example by proposing a strong initial schedule or choosing better branches. Or it could discover a genuinely new algorithm, together with a proof that the algorithm works and has a better worst-case running time. The second achievement is qualitatively different from the first: it changes what we know about the problem, not just how well we solve a particular instance.

Neither requires P = NP. An AI system could become extraordinarily effective on the instances we encounter in practice while the worst-case problem remains computationally hard. Conversely, a proof that P = NP would not automatically make today's AI models better at search. We would still need an algorithm with useful computational costs and an implementation suited to the problem.

### What a mathematical breakthrough would actually change

The implications of the recent claims therefore depend on what is established.

If ETH is false, a particular proposed exponential-time barrier for 3-SAT falls. This would affect complexity results conditional on that barrier, but it would not establish polynomial-time solvability. If a practical polynomial-time algorithm for 3-SAT were discovered, many discrete optimization problems could benefit through efficient reductions, and conventional computational one-way functions would face a much more fundamental challenge. If only integer factoring became efficient, RSA would be threatened without settling P versus NP. And if the Riemann hypothesis were proved, we would gain a major result about prime distribution without automatically obtaining an efficient factoring algorithm.

These are different outcomes. The fact that they appear together in the news does not make them logically equivalent.

What connects them is the possibility that AI can help us discover new ways to navigate difficult search spaces, and that precise verification can help distinguish a genuine discovery from a plausible-looking claim. Verification is a powerful source of feedback, not a guarantee that the search itself is cheap.

## Does better problem solving mean better understanding?

My intuition remains that P is not equal to NP. I have no proof of that, and it is not a prediction about how capable AI will become. It is a conjectural judgment about worst-case computational complexity.

Suppose that future AI systems routinely find proofs that humans struggle to discover. Suppose they also generate better schedules than existing solvers and discover algorithms that invalidate long-standing complexity assumptions. I would regard these as genuine achievements in problem solving, not merely as verification. The verifier did not supply the solution; something had to construct it.

But this still leaves open the question from my previous article on chess: what would count as evidence that the system understands the solution?

### Three different achievements

First, there is finding a result. A chess engine finds a strong move, an optimization system finds a good schedule, or a mathematical system constructs a proof.

Second, there is establishing what the result guarantees. A move is legal but not necessarily optimal. A schedule is feasible but not necessarily the best. A formal proof is valid relative to its statement and assumptions, but those assumptions and the intended interpretation still matter.

Third, there is understanding the structure behind the result. Can the system identify why a move works, which constraints make a scheduling problem difficult, or which mathematical idea makes a proof possible? Can it use that idea when the problem changes?

These distinctions become especially clear in optimization. Imagine that a hospital changes its staffing rules or that surgery durations become uncertain. A previously optimal schedule may no longer be feasible or useful. A system that understands the model should be able to identify which assumptions changed, reformulate the problem, and explain the resulting trade-offs. Repeatedly finding schedules that pass yesterday's checker would not be enough.

The same applies to a mathematical proof. A formally accepted proof may be a major discovery even if its central ideas are not yet accessible to people. But if a system can isolate the essential lemma, explain why weaker assumptions fail, and adapt the argument to related problems, that provides additional evidence of a more general capability.

### Beyond domains with precise verifiers

Chess, SAT, and formal mathematics offer unusually well-defined environments. We can specify the rules or statements, inspect a proposed answer, and often obtain useful feedback without acting in the physical world.

Many real-world tasks do not offer that convenience. A hospital schedule may satisfy every encoded constraint while overlooking an important clinical requirement. A robot may succeed in simulation because the simulator omitted a physical interaction. A scientific prediction may agree with existing observations but fail outside the conditions in which it was tested.

In such settings, the difficult question is not only how to search for an answer but also how to determine whether the checker represents the problem we actually care about. Improving the search algorithm does not automatically improve that representation.

This is why I would not equate a breakthrough in computational complexity with a complete account of intelligence. Even if P = NP, not every mathematical truth would become efficiently discoverable, and problems involving uncertain observations, incomplete specifications, or undecidability would not simply disappear.

At the same time, I do not think understanding must be inaccessible to a system trained through verification. Learning to construct successful arguments may help a model discover reusable abstractions. Whether it has done so is an empirical question: we can examine its explanations, test it under changed assumptions, and see whether it transfers the underlying ideas rather than merely reproducing successful outputs.

The lesson I take from chess and these mathematical developments is that verification can be an extraordinarily powerful foundation for learning and discovery. It can tell us when a candidate satisfies a precise criterion. It can guide search and help establish results that once seemed out of reach. But the ability to find a result, the evidence that it is correct, and the ability to understand and generalize its underlying ideas remain distinct.

As a chess player, I wanted a coach who could help me recognize an idea in the next game, not simply tell me which move was best in the last one. The same distinction is worth preserving as AI becomes a more capable participant in mathematics, optimization, and science.

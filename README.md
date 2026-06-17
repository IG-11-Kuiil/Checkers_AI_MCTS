# Checkers AI (Monte Carlo Tree Search)

A team-based university project where we built a checkers-playing AI using Monte Carlo Tree Search (MCTS) to compete against other agents.

## Project Overview

This project focused on designing an intelligent game-playing agent capable of evaluating board states, simulating future moves, and making decisions under time constraints.

## Team Contribution

As part of a two-person team, we worked together on the AI decision-making system, including:

- Monte Carlo Tree Search (MCTS) for move selection
- UCB1-based exploration/exploitation balancing
- Heuristic board evaluation (piece count, king advantage, board control)
- Risk-aware rollout simulations
- Time-managed search optimization
- Move validation and fallback recovery logic

## How It Works

The AI follows the four MCTS phases:

1. **Selection** — chooses promising nodes using UCB1
2. **Expansion** — generates valid next states
3. **Simulation** — runs randomized/heuristic rollouts
4. **Backpropagation** — updates win statistics through the tree

## Technical Concepts

- Monte Carlo Tree Search (MCTS)
- UCB1 optimization
- Adversarial search
- Heuristic evaluation
- Risk-aware simulations
- Time-constrained decision-making

## Notes

This was a university team project.  
The base game engine and board framework were partially provided, while our focus was on implementing and improving the AI strategy logic.

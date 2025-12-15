import time
from copy import deepcopy
import math
import random
from BoardClasses import Move, Board

def is_full_move_valid(board, move, turn):
    seq = move.seq
    if not seq or len(seq) < 2:
        return False
    letter = "B" if turn == 1 else "W"
    for i in range(len(seq) - 1):
        start, end = seq[i], seq[i+1]
        if not board.is_valid_move(start[0], start[1], end[0], end[1], letter):
            return False
        letter = "W" if letter == "B" else "B"
    return True

def test_move_valid(board, move, color):
    try:
        bcopy = deepcopy(board)
        bcopy.make_move(move, color)
        return True
    except Exception:
        return False

def heuristic_eval(board, player):
    # Revised evaluation: count kings with bonus.
    if player == 1:
        my_color = "B"
        opp_color = "W"
    else:
        my_color = "W"
        opp_color = "B"
    my_count = board.black_count if my_color == "B" else board.white_count
    opp_count = board.white_count if opp_color == "W" else board.black_count
    my_kings = sum(1 for row in board.board for checker in row if checker.color == my_color and checker.is_king)
    opp_kings = sum(1 for row in board.board for checker in row if checker.color == opp_color and checker.is_king)
    king_weight = 1.0
    score = (my_count + king_weight * my_kings) - (opp_count + king_weight * opp_kings)
    total = (my_count + opp_count) + king_weight * (my_kings + opp_kings)
    if total <= 0:
        return 0.5
    raw = score / total
    return (raw + 1) / 2.0

def risk_eval(board, player):
    # Sum extra capture lengths for opponent moves.
    opp = 1 if player == 2 else 2
    risk = 0
    opp_moves = board.get_all_possible_moves(opp)
    for group in opp_moves:
        for m in group:
            if len(m.seq) > 2:
                risk += (len(m.seq) - 2)
    return risk

class StudentAI():
    def __init__(self, col, row, p):
        self.col = col
        self.row = row
        self.p = p
        self.board = Board(col, row, p)
        self.board.initialize_game()
        self.color = 2
        self.opponent = {1: 2, 2: 1}
        self.time_left = 8 * 60

    def get_move(self, move):
        if len(move) != 0:
            self.board.make_move(move, self.opponent[self.color])
        else:
            self.color = 1
        valid_moves = []
        for group in self.board.get_all_possible_moves(self.color):
            valid_moves.extend(group)
        if len(valid_moves) == 1:
            self.board.make_move(valid_moves[0], self.color)
            return valid_moves[0]
        tree = MCTS(self.board, self.color)
        best_move = tree.run(self.time_left, C=1.4)  # Using higher exploration constant
        self.time_left -= tree.time_taken
        valid_moves = []
        for group in self.board.get_all_possible_moves(self.color):
            valid_moves.extend(group)
        valid_moves_str = [str(m) for m in valid_moves]
        if not best_move or str(best_move) not in valid_moves_str:
            best_move = random.choice(valid_moves) if valid_moves else Move([])
        if not test_move_valid(self.board, best_move, self.color):
            best_move = random.choice(valid_moves) if valid_moves else Move([])
        self.board.make_move(best_move, self.color)
        return best_move

class MCTS():
    def __init__(self, board, start_color):
        self.board = deepcopy(board)
        self.root = Node(parent=None, move=None, color=start_color)
        self.rollouts = 0
        self.time_taken = 0

    def selection(self, C):
        tmp_board = deepcopy(self.board)
        current_node = self.root
        while current_node.children:
            valid_children = []
            for child in current_node.children[:]:
                if is_full_move_valid(tmp_board, child.move, current_node.color):
                    valid_children.append(child)
                else:
                    current_node.children.remove(child)
            if not valid_children:
                break
            values = [(child, child.UCB1(C)) for child in valid_children]
            best_value = max(val for child, val in values)
            best_children = [child for child, val in values if val == best_value]
            chosen_child = random.choice(best_children)
            try:
                tmp_board.make_move(chosen_child.move, current_node.color)
            except Exception:
                current_node.children.remove(chosen_child)
                continue
            current_node = chosen_child
            if current_node.visits == 0:
                return current_node, tmp_board
        if not self.game_over(current_node, tmp_board):
            self.expansion(current_node, tmp_board)
        return current_node, tmp_board

    def expansion(self, node, board):
        next_color = 1 if node.color == 2 else 2
        move_groups = board.get_all_possible_moves(node.color)
        moves = []
        for group in move_groups:
            moves.extend(group)
        if moves:
            node.set_children([Node(node, move, next_color) for move in moves])

    def simulation(self, node, board):
        current_turn = node.color
        max_depth = 100  # Increased simulation depth for deeper lookahead
        depth = 0
        board.invalid = False
        capture_bonus = 1.0  # Increased bonus for capturing moves
        risk_weight = 0.1    # Reduced risk penalty for aggressive play
        while board.is_win(current_turn) == 0 and depth < max_depth:
            move_groups = board.get_all_possible_moves(current_turn)
            moves = []
            for group in move_groups:
                moves.extend(group)
            if not moves:
                break
            # Increase randomness: 30% chance to choose a random move.
            if random.random() < 0.3:
                best_move = random.choice(moves)
            else:
                capturing_moves = [m for m in moves if len(m.seq) > 2]
                if capturing_moves:
                    weights = [len(m.seq) for m in capturing_moves]
                    best_move = random.choices(capturing_moves, weights=weights, k=1)[0]
                else:
                    best_move = None
                    best_val = -float('inf')
                    for m in moves:
                        try:
                            temp_board = deepcopy(board)
                            temp_board.make_move(m, current_turn)
                            bonus = capture_bonus * (len(m.seq) - 2) if len(m.seq) > 2 else 0
                            val = heuristic_eval(temp_board, current_turn) + bonus - risk_weight * risk_eval(temp_board, current_turn)
                            if val > best_val:
                                best_val = val
                                best_move = m
                        except Exception:
                            continue
            if best_move is None:
                break
            try:
                board.make_move(best_move, current_turn)
            except Exception:
                board.invalid = True
                break
            current_turn = 1 if current_turn == 2 else 2
            depth += 1
        if board.is_win(current_turn) != 0:
            terminal = board.is_win(current_turn)
            if terminal == -1:
                return 0.5
            else:
                return 1 if terminal == node.color else 0
        else:
            return heuristic_eval(board, node.color) - risk_weight * risk_eval(board, node.color)

    def back_propagation(self, node, reward):
        curr_node = node
        while curr_node:
            curr_node.visits += 1
            curr_node.wins += reward
            reward = 1 - reward
            curr_node = curr_node.parent

    def run(self, time_left, C=1.4, time_scaling='linear'):
        if time_left < 0.5:
            move_groups = self.board.get_all_possible_moves(self.root.color)
            moves = [m for group in move_groups for m in group]
            return random.choice(moves) if moves else Move([])
        else:
            if time_left < 5:
                time_per_move = 0.5
            elif time_left < 10:
                time_per_move = 1
            elif time_left < 30:
                time_per_move = 5
            else:
                time_per_move = 20
            sims = 0
            start = time.process_time()
            # Allow more simulations if time permits.
            while time.process_time() - start < time_per_move and sims < 60000:
                node_sim, board_copy = self.selection(C)
                reward = self.simulation(node_sim, board_copy)
                self.back_propagation(node_sim, reward)
                sims += 1
            self.time_taken += (time.process_time() - start)
            if self.root.children:
                best_node = max(self.root.children, key=lambda n: n.visits)
                return best_node.move
            else:
                move_groups = self.board.get_all_possible_moves(self.root.color)
                moves = [m for group in move_groups for m in group]
                return random.choice(moves) if moves else Move([])

    def game_over(self, node, board):
        return board.is_win(node.color) != 0

class Node():
    def __init__(self, parent, move, color):
        self.parent = parent
        self.move = move
        self.color = color
        self.children = []
        self.visits = 0
        self.wins = 0

    def set_children(self, children: list) -> None:
        self.children.extend(children)

    def UCB1(self, C: float) -> float:
        if self.visits == 0:
            return 0 if C == 0 else math.inf
        else:
            parent_visits = self.parent.visits if self.parent and self.parent.visits > 0 else 1
            return self.wins / self.visits + C * math.sqrt(math.log(parent_visits) / self.visits)

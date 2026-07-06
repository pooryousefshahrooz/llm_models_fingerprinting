"""
Prompt catalogue, organized by task category.

Each category maps to a list of "sessions". A session is itself a list of
turns (strings). A session with one turn is a single-turn interaction; a
session with 2+ turns is a multi-turn conversation, where later turns
naturally follow on from the model's previous answer (e.g. "now add
error handling to that function"). The client sends turns sequentially
over the same TLS connection/container, carrying the growing conversation
as context, so the capture contains real multi-turn traffic.

Turn count is part of the label space: the dataset build step records how
many turns were in each captured session, so multi-turn vs. single-turn
traffic can be sliced and compared just like temperature or feature set.

The categories below are hand-written. If prompts/real_sessions.json exists
(produced by fetch_public_conversations.py, sampled from real multi-turn
LMSYS-Chat-1M conversations), its sessions are added as an extra
"real_conversations" category so real user phrasing/follow-ups are part of
the sweep too.
"""

import json
from pathlib import Path

CATEGORIES = {

    "coding": [
        ["Write a Python function that returns the nth Fibonacci number."],
        ["Write a Python function to check if a string is a palindrome."],
        ["Implement binary search in Python."],
        [
            "Write a Python function that sorts a list of integers using bubble sort.",
            "Now add a parameter to sort in descending order instead.",
            "Now add input validation that raises a ValueError if the list contains non-integers.",
        ],
        [
            "Write a function that counts how many times each word appears in a list of strings.",
            "Now make it case-insensitive.",
            "Now return only the top 3 most frequent words.",
        ],
    ],

    "summarization": [
        [
            "Summarize the following in two sentences: The mine owners at Potosi have a right "
            "to the mita of 13,300 Indians, who each earn 4 reals a day. Others who hire "
            "themselves out voluntarily earn between 12 and 24 reals depending on skill."
        ],
        [
            "Summarize the main points of this passage: We have petitioned, we have "
            "remonstrated, we have supplicated, and we have been spurned with contempt from "
            "the foot of the throne. There is no longer any room for hope. The war is "
            "actually begun. Why stand we here idle?"
        ],
        [
            "Summarize this treaty article: The Parties agree that an armed attack against "
            "one or more of them in Europe or North America shall be considered an attack "
            "against them all, and each will assist the Party attacked by taking such action "
            "as it deems necessary, including the use of armed force."
        ],
        [
            "Summarize this paragraph in one sentence: A drunkard in the gutter is just "
            "where he ought to be. The law of survival of the fittest was not made by man "
            "and cannot be abrogated by man.",
            "Now summarize it again, but for a 10-year-old.",
        ],
    ],

    "reasoning": [
        ["Is the number 91 prime? Show your reasoning."],
        ["A farmer has a fox, a chicken, and a bag of grain, and a boat that fits only the "
         "farmer and one item. The fox eats the chicken and the chicken eats the grain if "
         "left alone together. Describe the crossing sequence."],
        ["You have 12 balls, identical except one that is heavier or lighter. Using a balance "
         "scale exactly 3 times, describe how to find the odd ball."],
        [
            "Alice, Bob, and Carol each make one true and one false statement. Alice says "
            "'Bob is lying' and 'Carol is telling the truth.' Bob says 'Alice is telling the "
            "truth' and 'Carol is lying.' Carol says 'Alice is lying' and 'Bob is telling the "
            "truth.' Who is making which type of statement?",
            "Now explain why the alternative assignment doesn't work.",
        ],
    ],

    "translation": [
        ["Translate this sentence into French: The weather has been unusually cold this week."],
        ["Translate this sentence into Spanish: I would like to book a table for two at 8pm."],
        ["Translate this paragraph into German: Our flight was delayed by three hours, so we "
         "missed our connection and had to rebook for the next morning."],
        [
            "Translate into Japanese: Thank you for your help with the project.",
            "Now translate the same sentence into a more formal register.",
        ],
    ],

    "information_extraction": [
        ["Extract the named entities (people, organizations, locations) from: Apple CEO Tim "
         "Cook announced the new headquarters in Austin, Texas during a press event with "
         "officials from the state government."],
        ["Extract all dates and monetary amounts mentioned in: The contract was signed on "
         "March 3, 2021 for an initial payment of $45,000, followed by quarterly installments "
         "of $12,500 starting June 1, 2021."],
        ["Extract the key-value pairs (field: value) from this invoice text: Invoice #4471, "
         "Client: Meridian Logistics, Due Date: 2024-11-15, Amount Due: $2,340.00."],
        [
            "Extract all product names and prices from: The store sells a Widget A for $9.99, "
            "a Widget B for $14.50, and a premium Widget C bundle for $29.99.",
            "Now output that as a JSON list of objects with 'name' and 'price' fields.",
        ],
    ],

    "creative_writing": [
        ["Write a short poem about the changing seasons."],
        ["Write a one-paragraph short story about a lighthouse keeper who finds a message "
         "in a bottle."],
        ["Write an opening line for a mystery novel set on a train."],
        [
            "Write a two-sentence story about a robot learning to paint.",
            "Now continue the story with what happens when the robot's painting is discovered.",
            "Now write an ending where the robot decides to keep painting in secret.",
        ],
    ],
}

_REAL_SESSIONS_PATH = Path(__file__).resolve().parent / "real_sessions.json"
if _REAL_SESSIONS_PATH.exists():
    CATEGORIES["real_conversations"] = json.loads(_REAL_SESSIONS_PATH.read_text())


def flat_session_count():
    return sum(len(sessions) for sessions in CATEGORIES.values())


if __name__ == "__main__":
    for category, sessions in CATEGORIES.items():
        turn_counts = [len(s) for s in sessions]
        print(f"{category:24s} sessions={len(sessions):2d}  turns/session={turn_counts}")
    print(f"\nTotal sessions: {flat_session_count()}")

# Preset concept definitions to maintain category consistency across text and images
# - food101_classes: folders to keep from Food-101
# - keywords_any: words we search for in menu descriptions (case-insensitive)
# - category_substrings: substrings to match in vendor/menu categories

CONCEPTS = {
    "american_diner": {
        "food101_classes": [
            "hamburger",
            "hot_dog",
            "club_sandwich",
            "chicken_wings",
        ],
        "keywords_any": [
            "burger", "hot dog", "sandwich", "wings", "bbq", "bacon", "cheddar",
            "american", "grill"
        ],
        "category_substrings": ["American", "Burger", "Sandwich", "Wings", "Hot Dog"]
    },
    "italian_bistro": {
        "food101_classes": [
            "pizza",
            "spaghetti_bolognese",
            "risotto",
            "tiramisu",
        ],
        "keywords_any": [
            "pasta", "garlic", "basil", "tomato", "mozzarella", "risotto",
            "tiramisu", "italian", "pizza"
        ],
        "category_substrings": ["Italian", "Pizza", "Pasta", "Risotto"]
    },
    "japanese_sushi_bar": {
        "food101_classes": [
            "sushi",
            "miso_soup",
            "ramen",
            "tempura",
        ],
        "keywords_any": [
            "sushi", "tuna", "salmon", "nori", "ramen", "tempura", "umami", "miso",
            "wasabi"
        ],
        "category_substrings": ["Japanese", "Sushi", "Ramen", "Tempura"]
    },
}

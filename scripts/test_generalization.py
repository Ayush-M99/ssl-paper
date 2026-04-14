from predict import DisasterPredictor

predictor = DisasterPredictor()

test_cases = [
    # Seen-style (should work)
    "Hurricane Harvey caused massive flooding in Texas",

    # Unseen event (should fail)
    "Typhoon Mawar destroying homes and causing severe flooding",

    # Pure concept (should ideally work, but might fail)
    "Water levels rising rapidly, roads submerged, people trapped",

    # Clean wildfire
    "Smoke visible for miles, forest burning uncontrollably",

    # Clean earthquake
    "Ground shaking violently, buildings collapsing everywhere"
]

for text in test_cases:
    print("\n-----------------------------------")
    result = predictor.predict_one(text)
    print(f"Text: {text}")
    print(f"Prediction: {result['predicted_class']} ({result['confidence']:.2%})")
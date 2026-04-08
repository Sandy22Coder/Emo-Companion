from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import base64
from PIL import Image
from io import BytesIO
import numpy as np
import random

app = Flask(__name__)

# Load text model
model_path = "final_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Emotion labels
emotion_labels = ["Sadness", "Joy", "Love", "Anger", "Fear", "Surprise"]

# Emotion to recommendations (list format)
emotion_recommendations = {
    "Sadness": {
        "movies": [
            "The Pursuit of Happyness", "Inside Out", "The Fault in Our Stars", "A Beautiful Mind", "Bridge to Terabithia",
            "My Girl", "The Green Mile", "Hachi: A Dog's Tale", "Schindler's List", "Grave of the Fireflies",
            "The Boy in the Striped Pajamas", "Blue Valentine", "Million Dollar Baby", "Philadelphia", "Requiem for a Dream",
            "Lion", "Manchester by the Sea", "Dancer in the Dark", "Leaving Las Vegas", "Dead Poets Society"
        ],
        "songs": [
            "Fix You - Coldplay", "Let Her Go - Passenger", "Someone Like You - Adele", "Say Something - A Great Big World",
            "All I Want - Kodaline", "The Night We Met - Lord Huron", "Skinny Love - Bon Iver", "Hurt - Johnny Cash",
            "Creep - Radiohead", "Tears in Heaven - Eric Clapton", "Breathe Me - Sia", "Everybody Hurts - R.E.M.",
            "I Will Always Love You - Whitney Houston", "The A Team - Ed Sheeran", "Yesterday - The Beatles",
            "With or Without You - U2", "Back to Black - Amy Winehouse", "Stay With Me - Sam Smith",
            "Jealous - Labrinth", "How to Save a Life - The Fray"
        ]
    },
    "Joy": {
        "movies": [
            "The Intouchables", "Mamma Mia!", "Paddington 2", "Singin' in the Rain", "Up",
            "La La Land", "Forrest Gump", "The Grand Budapest Hotel", "Amélie", "The Secret Life of Walter Mitty",
            "Yes Man", "School of Rock", "Finding Nemo", "Coco", "Zootopia",
            "Julie & Julia", "Love Actually", "The Greatest Showman", "The Lego Movie", "Chef"
        ],
        "songs": [
            "Happy - Pharrell Williams", "Can’t Stop the Feeling! - Justin Timberlake", "Walking on Sunshine - Katrina & The Waves",
            "Good as Hell - Lizzo", "Best Day of My Life - American Authors", "I Gotta Feeling - The Black Eyed Peas",
            "Shake It Off - Taylor Swift", "Uptown Funk - Bruno Mars", "On Top of the World - Imagine Dragons",
            "Firework - Katy Perry", "Valerie - Amy Winehouse", "I'm Yours - Jason Mraz",
            "Stronger - Kelly Clarkson", "Sugar - Maroon 5", "Wake Me Up - Avicii",
            "Counting Stars - OneRepublic", "Beautiful Day - U2", "Dog Days Are Over - Florence + The Machine",
            "Don’t Stop Me Now - Queen", "Good Time - Owl City & Carly Rae Jepsen"
        ]
    },
    "Love": {
        "movies": [
            "The Notebook", "Before Sunrise", "Titanic", "Notting Hill", "Pride and Prejudice",
            "La La Land", "Eternal Sunshine of the Spotless Mind", "A Walk to Remember", "The Vow", "The Time Traveler’s Wife",
            "Me Before You", "The Spectacular Now", "To All the Boys I've Loved Before", "Call Me by Your Name", "The Age of Adaline",
            "Love, Simon", "500 Days of Summer", "About Time", "Silver Linings Playbook", "Brooklyn"
        ],
        "songs": [
            "Perfect - Ed Sheeran", "All of Me - John Legend", "Thinking Out Loud - Ed Sheeran",
            "Just the Way You Are - Bruno Mars", "Make You Feel My Love - Adele", "I Don't Want to Miss a Thing - Aerosmith",
            "A Thousand Years - Christina Perri", "You Are the Reason - Calum Scott", "Say You Won’t Let Go - James Arthur",
            "Can’t Help Falling in Love - Elvis Presley", "Bleeding Love - Leona Lewis", "Truly Madly Deeply - Savage Garden",
            "Shallow - Lady Gaga & Bradley Cooper", "Love Story - Taylor Swift", "Marry Me - Train",
            "I Won’t Give Up - Jason Mraz", "Love Me Like You Do - Ellie Goulding", "Because You Loved Me - Celine Dion",
            "Your Song - Elton John", "Always Remember Us This Way - Lady Gaga"
        ]
    },
    "Anger": {
        "movies": [
            "John Wick", "Joker", "Gladiator", "Fight Club", "Mad Max: Fury Road",
            "Whiplash", "Falling Down", "Training Day", "American History X", "The Revenant",
            "Oldboy", "Kill Bill", "Scarface", "The Dark Knight", "Uncut Gems",
            "Prisoners", "There Will Be Blood", "The Hateful Eight", "Nightcrawler", "The Machinist"
        ],
        "songs": [
            "Lose Yourself - Eminem", "Stronger - Kanye West", "Killing in the Name - Rage Against the Machine",
            "Break Stuff - Limp Bizkit", "Numb - Linkin Park", "Smells Like Teen Spirit - Nirvana",
            "In the End - Linkin Park", "Chop Suey! - System of a Down", "Bulls on Parade - Rage Against the Machine",
            "I’m Not Okay - My Chemical Romance", "One Step Closer - Linkin Park", "Headstrong - Trapt",
            "You Oughta Know - Alanis Morissette", "Bad Guy - Billie Eilish", "Animal I Have Become - Three Days Grace",
            "Bodies - Drowning Pool", "Stronger (What Doesn’t Kill You) - Kelly Clarkson",
            "My Songs Know What You Did in the Dark - Fall Out Boy", "The Pretender - Foo Fighters", "Papercut - Linkin Park"
        ]
    },
    "Fear": {
        "movies": [
            "The Conjuring", "Get Out", "A Quiet Place", "Hereditary", "The Babadook",
            "It", "The Ring", "The Shining", "The Witch", "Us",
            "Midsommar", "Sinister", "The Others", "The Exorcist", "Insidious",
            "Paranormal Activity", "The Sixth Sense", "Don’t Breathe", "1408", "The Invisible Man"
        ],
        "songs": [
            "Disturbia - Rihanna", "Thriller - Michael Jackson", "Bury a Friend - Billie Eilish",
            "Monster - Skillet", "Haunted - Taylor Swift", "Heathens - Twenty One Pilots",
            "Animals - Martin Garrix", "Creep - Radiohead", "E.T. - Katy Perry", "Demons - Imagine Dragons",
            "Dark Horse - Katy Perry", "Monster - Imagine Dragons", "Ghost - Ella Henderson", "Black Magic - Little Mix",
            "Control - Halsey", "Mad World - Gary Jules", "People Are Strange - The Doors",
            "In the End - Black Veil Brides", "Zombie - The Cranberries", "Bring Me to Life - Evanescence"
        ]
    },
    "Surprise": {
        "movies": [
            "Inception", "The Prestige", "Interstellar", "Knives Out", "Parasite",
            "Shutter Island", "Gone Girl", "The Sixth Sense", "Arrival", "The Others",
            "The Game", "Tenet", "The Usual Suspects", "Coherence", "Ex Machina",
            "Memento", "Now You See Me", "The Illusionist", "Primal Fear", "Oldboy"
        ],
        "songs": [
            "Bohemian Rhapsody - Queen", "Clint Eastwood - Gorillaz", "Take On Me - a-ha",
            "Feel Good Inc. - Gorillaz", "Some Nights - fun.", "Somebody That I Used to Know - Gotye",
            "Electric Feel - MGMT", "Radioactive - Imagine Dragons", "Pumped Up Kicks - Foster the People",
            "Midnight City - M83", "Bittersweet Symphony - The Verve", "Viva La Vida - Coldplay",
            "Sail - AWOLNATION", "Seven Nation Army - The White Stripes", "Chandelier - Sia",
            "Somewhere Only We Know - Keane", "Take Me Out - Franz Ferdinand", "Royals - Lorde",
            "Toxic - Britney Spears", "Dog Days Are Over - Florence + The Machine"
        ]
    }
}

@app.route('/')
def index():
    return render_template('main.html')

@app.route('/predict', methods=['POST'])
def predict_text():
    text = request.form['text']
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        prediction_id = torch.argmax(logits, dim=-1).item()

    predicted_emotion = emotion_labels[prediction_id]
    rec = emotion_recommendations[predicted_emotion]
    movie = random.choice(rec["movies"])
    song = random.choice(rec["songs"])

    return jsonify({
        "prediction": predicted_emotion,
        "movie": movie,
        "song": song
    })

@app.route('/predict_webcam_image', methods=['POST'])
def predict_webcam_image():
    data = request.get_json()
    image_data = data.get("image")

    if not image_data:
        return jsonify({"error": "No image data received"}), 400

    header, encoded = image_data.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    image = Image.open(BytesIO(img_bytes)).convert("RGB")
    image_np = np.array(image)

    # TEMPORARY: Dummy emotion prediction
    dummy_emotion = random.choice(emotion_labels)
    rec = emotion_recommendations[dummy_emotion]
    movie = random.choice(rec["movies"])
    song = random.choice(rec["songs"])

    return jsonify({
        "prediction": dummy_emotion,
        "movie": movie,
        "song": song
    })

if __name__ == '__main__':
    app.run(debug=True)

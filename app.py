from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from functools import wraps
import os
import json
import re

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'plant-thrive-predictor-secret-key-2024')

# ================= LOAD ML MODEL =================

import pickle

try:
    with open("plant_model.pkl", "rb") as f:
        data = pickle.load(f)

    plant_model = data["model"]
    encoders = data["encoders"]
    feature_columns = data["feature_columns"]



except Exception as e:
    print("❌ Model Loading Error:", e)

    plant_model = None
    encoders = None

# Simple in-memory user storage (use a database in production)
users_db = {}

# Plant database with care information
PLANTS_DATABASE = {
    "Snake Plant": {
        "scientific_name": "Sansevieria trifasciata",
        "light": "Low to High",
        "water": "Low",
        "humidity": "Low",
        "temperature": "Warm",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "One of the most tolerant houseplants. Can survive in low light and infrequent watering.",
        "care_tips": [
            "Water only when soil is completely dry",
            "Can tolerate low light but grows faster in bright indirect light",
            "Avoid overwatering - the main cause of death",
            "Wipe leaves occasionally to remove dust"
        ],
        "common_problems": ["Root rot from overwatering", "Brown tips from chlorinated water"]
    },
    "Pothos": {
        "scientific_name": "Epipremnum aureum",
        "light": "Low to Medium",
        "water": "Medium",
        "humidity": "Medium",
        "temperature": "Moderate",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "Fast-growing vine that's perfect for beginners. Excellent air purifier.",
        "care_tips": [
            "Water when top inch of soil is dry",
            "Trim regularly to encourage bushier growth",
            "Can be grown in water indefinitely",
            "Thrives in fluorescent light"
        ],
        "common_problems": ["Yellow leaves from overwatering", "Leggy growth in low light"]
    },
    "Peace Lily": {
        "scientific_name": "Spathiphyllum",
        "light": "Low to Medium",
        "water": "Medium to High",
        "humidity": "High",
        "temperature": "Moderate",
        "soil": "Peat",
        "difficulty": "Easy",
        "description": "Beautiful flowering plant that thrives in shade. Great air purifier.",
        "care_tips": [
            "Keep soil consistently moist but not soggy",
            "Mist leaves regularly for humidity",
            "Wilts dramatically when thirsty but recovers quickly",
            "Remove spent flowers to encourage new blooms"
        ],
        "common_problems": ["Brown leaf tips from low humidity", "No flowers without enough light"]
    },
    "Spider Plant": {
        "scientific_name": "Chlorophytum comosum",
        "light": "Medium",
        "water": "Medium",
        "humidity": "Medium",
        "temperature": "Cool to Moderate",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "Produces baby plants on runners. One of the best air-purifying plants.",
        "care_tips": [
            "Use filtered water to prevent brown tips",
            "Let soil dry slightly between waterings",
            "Propagate babies in water or soil",
            "Prefers to be slightly root-bound"
        ],
        "common_problems": ["Brown tips from fluoride in water", "Pale leaves from too much sun"]
    },
    "Aloe Vera": {
        "scientific_name": "Aloe barbadensis miller",
        "light": "High",
        "water": "Low",
        "humidity": "Low",
        "temperature": "Warm",
        "soil": "Sandy",
        "difficulty": "Easy",
        "description": "Medicinal succulent with gel that soothes burns. Drought-tolerant.",
        "care_tips": [
            "Water deeply but infrequently",
            "Needs bright, direct sunlight",
            "Use cactus/succulent soil mix",
            "Propagate from offsets (pups)"
        ],
        "common_problems": ["Mushy leaves from overwatering", "Brown leaves from sunburn"]
    },
    "Rubber Plant": {
        "scientific_name": "Ficus elastica",
        "light": "Medium to High",
        "water": "Medium",
        "humidity": "Medium",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Medium",
        "description": "Striking glossy leaves. Can grow into a tall indoor tree.",
        "care_tips": [
            "Wipe leaves with damp cloth to keep glossy",
            "Water when top inch of soil is dry",
            "Rotate for even growth",
            "Prune to control height and encourage branching"
        ],
        "common_problems": ["Leaf drop from temperature changes", "Pests like scale insects"]
    },
    "ZZ Plant": {
        "scientific_name": "Zamioculcas zamiifolia",
        "light": "Low to Medium",
        "water": "Low",
        "humidity": "Low",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "Extremely drought-tolerant with glossy leaves. Nearly indestructible.",
        "care_tips": [
            "Water only when soil is completely dry",
            "Can survive months without water",
            "Tolerates low light well",
            "Grows from rhizomes underground"
        ],
        "common_problems": ["Yellow leaves from overwatering", "Slow growth is normal"]
    },
    "Monstera": {
        "scientific_name": "Monstera deliciosa",
        "light": "Medium to High",
        "water": "Medium",
        "humidity": "High",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Medium",
        "description": "Iconic split-leaf plant. Fast grower with dramatic foliage.",
        "care_tips": [
            "Provide support for climbing",
            "Mist regularly or use a humidifier",
            "Water when top 2 inches are dry",
            "Fenestrations develop with maturity and light"
        ],
        "common_problems": ["Yellow leaves from overwatering", "No splits in low light"]
    },
    "Fiddle Leaf Fig": {
        "scientific_name": "Ficus lyrata",
        "light": "High",
        "water": "Medium",
        "humidity": "Medium to High",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Hard",
        "description": "Trendy plant with large violin-shaped leaves. Requires consistent care.",
        "care_tips": [
            "Keep in consistent location - hates change",
            "Water when top inch is dry",
            "Clean leaves regularly",
            "Rotate weekly for even growth"
        ],
        "common_problems": ["Brown spots from inconsistent watering", "Leaf drop from drafts"]
    },
    "Chinese Evergreen": {
        "scientific_name": "Aglaonema",
        "light": "Low to Medium",
        "water": "Medium",
        "humidity": "Medium",
        "temperature": "Moderate to Warm",
        "soil": "Peat",
        "difficulty": "Easy",
        "description": "Colorful foliage plant that thrives in low light. Very adaptable.",
        "care_tips": [
            "Keep away from cold drafts",
            "Water when soil is partially dry",
            "Variegated types need more light",
            "Mist occasionally in dry conditions"
        ],
        "common_problems": ["Brown edges from dry air", "Yellowing from cold temperatures"]
    },
    "Boston Fern": {
        "scientific_name": "Nephrolepis exaltata",
        "light": "Medium",
        "water": "High",
        "humidity": "High",
        "temperature": "Cool to Moderate",
        "soil": "Peat",
        "difficulty": "Medium",
        "description": "Lush, feathery fronds. Excellent for hanging baskets.",
        "care_tips": [
            "Keep soil consistently moist",
            "Mist daily or use humidity tray",
            "Trim brown fronds at base",
            "Keep away from heating vents"
        ],
        "common_problems": ["Brown fronds from low humidity", "Leaf drop in dry air"]
    },
    "Jade Plant": {
        "scientific_name": "Crassula ovata",
        "light": "High",
        "water": "Low",
        "humidity": "Low",
        "temperature": "Moderate to Warm",
        "soil": "Sandy",
        "difficulty": "Easy",
        "description": "Lucky money tree succulent. Can live for decades with proper care.",
        "care_tips": [
            "Water thoroughly when soil is dry",
            "Needs 4+ hours of direct sun",
            "Prune to shape as desired",
            "Can be propagated from leaf cuttings"
        ],
        "common_problems": ["Shriveled leaves from underwatering", "Soft stems from overwatering"]
    },
    "Calathea": {
        "scientific_name": "Calathea spp.",
        "light": "Low to Medium",
        "water": "Medium to High",
        "humidity": "High",
        "temperature": "Moderate to Warm",
        "soil": "Peat",
        "difficulty": "Hard",
        "description": "Prayer plant with stunning patterned leaves. Leaves move throughout the day.",
        "care_tips": [
            "Use filtered or distilled water only",
            "Keep humidity above 50%",
            "Never let soil dry out completely",
            "Avoid direct sunlight"
        ],
        "common_problems": ["Crispy edges from tap water", "Fading patterns in low light"]
    },
    "Dracaena": {
        "scientific_name": "Dracaena spp.",
        "light": "Medium",
        "water": "Low to Medium",
        "humidity": "Medium",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "Architectural plant with sword-like leaves. Many varieties available.",
        "care_tips": [
            "Use filtered water to prevent brown tips",
            "Water when top half of soil is dry",
            "Trim brown tips with sharp scissors",
            "Sensitive to fluoride and salts"
        ],
        "common_problems": ["Brown tips from chemicals in water", "Yellowing from overwatering"]
    },
    "Philodendron": {
        "scientific_name": "Philodendron spp.",
        "light": "Low to Medium",
        "water": "Medium",
        "humidity": "Medium",
        "temperature": "Moderate to Warm",
        "soil": "Well-draining",
        "difficulty": "Easy",
        "description": "Classic houseplant with heart-shaped leaves. Very forgiving.",
        "care_tips": [
            "Water when top inch is dry",
            "Tolerates various light conditions",
            "Prune to control size and shape",
            "Easily propagated in water"
        ],
        "common_problems": ["Yellow leaves from overwatering", "Leggy growth in low light"]
    }
}

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Prediction logic (rule-based system)
def get_plant_recommendation(light, water, humidity, temperature, soil):
    """Get plant recommendation based on growing conditions"""
    
    conditions = {
        'light': light,
        'water': water,
        'humidity': humidity,
        'temperature': temperature,
        'soil': soil
    }
    
    # Score each plant based on condition match
    plant_scores = {}
    
    condition_map = {
        'light': {
            'Low': ['Low', 'Low to Medium', 'Low to High'],
            'Medium': ['Medium', 'Low to Medium', 'Medium to High', 'Low to High'],
            'High': ['High', 'Medium to High', 'Low to High']
        },
        'water': {
            'Low': ['Low', 'Low to Medium'],
            'Medium': ['Medium', 'Low to Medium', 'Medium to High'],
            'High': ['High', 'Medium to High']
        },
        'humidity': {
            'Low': ['Low', 'Low to Medium'],
            'Medium': ['Medium', 'Low to Medium', 'Medium to High'],
            'High': ['High', 'Medium to High']
        },
        'temperature': {
            'Cold': ['Cool', 'Cool to Moderate'],
            'Cool': ['Cool', 'Cool to Moderate', 'Moderate'],
            'Moderate': ['Moderate', 'Cool to Moderate', 'Moderate to Warm'],
            'Warm': ['Warm', 'Moderate to Warm']
        },
        'soil': {
            'Sandy': ['Sandy', 'Well-draining'],
            'Loamy': ['Loamy', 'Well-draining', 'Peat'],
            'Clay': ['Clay', 'Peat'],
            'Peat': ['Peat', 'Well-draining'],
            'Well-draining': ['Well-draining', 'Sandy', 'Loamy']
        }
    }
    
    for plant_name, plant_data in PLANTS_DATABASE.items():
        score = 0
        
        # Check light
        if plant_data['light'] in condition_map['light'].get(light, []):
            score += 20
        
        # Check water
        if plant_data['water'] in condition_map['water'].get(water, []):
            score += 20
        
        # Check humidity
        if plant_data['humidity'] in condition_map['humidity'].get(humidity, []):
            score += 20
        
        # Check temperature
        if plant_data['temperature'] in condition_map['temperature'].get(temperature, []):
            score += 20
        
        # Check soil
        if plant_data['soil'] in condition_map['soil'].get(soil, []):
            score += 20
        
        plant_scores[plant_name] = score
    
    # Sort by score
    sorted_plants = sorted(plant_scores.items(), key=lambda x: x[1], reverse=True)
    best_plant = sorted_plants[0]
    
    survival_prob = best_plant[1]
    
    if survival_prob >= 80:
        status = 'success'
        prediction = 'Excellent Growing Conditions!'
    elif survival_prob >= 60:
        status = 'success'
        prediction = 'Good Growing Conditions'
    elif survival_prob >= 40:
        status = 'warning'
        prediction = 'Moderate Growing Conditions'
    else:
        status = 'error'
        prediction = 'Challenging Growing Conditions'
    
    # Get care tips for the recommended plant
    recommended_plant = best_plant[0]
    care_tips = PLANTS_DATABASE[recommended_plant]['care_tips']
    
    return {
        'status': status,
        'prediction': prediction,
        'survival_probability': f"{survival_prob}%",
        'risk_probability': f"{100 - survival_prob}%",
        'recommended_plant': recommended_plant,
        'care_tips': care_tips,
        'input_summary': conditions
    }

# AI Chatbot response generator
def generate_chat_response(message):
    """Generate a response for plant-related questions"""
    message_lower = message.lower()
    
    # Check if asking about a specific plant
    for plant_name, plant_data in PLANTS_DATABASE.items():
        if plant_name.lower() in message_lower:
            if any(word in message_lower for word in ['care', 'how to', 'tips', 'help']):
                tips = '\n'.join([f"- {tip}" for tip in plant_data['care_tips']])
                return f"Here are care tips for {plant_name} ({plant_data['scientific_name']}):\n\n{tips}\n\nDifficulty: {plant_data['difficulty']}\nLight: {plant_data['light']}\nWater: {plant_data['water']}"
            
            elif any(word in message_lower for word in ['problem', 'issue', 'dying', 'yellow', 'brown', 'drooping']):
                problems = '\n'.join([f"- {prob}" for prob in plant_data['common_problems']])
                return f"Common problems with {plant_name}:\n\n{problems}\n\nGeneral tip: Check your watering schedule and light conditions first!"
            
            elif any(word in message_lower for word in ['light', 'sun']):
                return f"{plant_name} prefers {plant_data['light']} light conditions. {plant_data['description']}"
            
            elif any(word in message_lower for word in ['water', 'watering']):
                return f"{plant_name} needs {plant_data['water']} watering frequency. {plant_data['care_tips'][0]}"
            
            else:
                return f"**{plant_name}** ({plant_data['scientific_name']})\n\n{plant_data['description']}\n\nDifficulty: {plant_data['difficulty']}\nLight: {plant_data['light']}\nWater: {plant_data['water']}\nHumidity: {plant_data['humidity']}"
    
    # General questions
    if any(word in message_lower for word in ['beginner', 'easy', 'first plant', 'start']):
        easy_plants = [name for name, data in PLANTS_DATABASE.items() if data['difficulty'] == 'Easy']
        return f"Great plants for beginners:\n\n" + '\n'.join([f"- {p}" for p in easy_plants[:5]]) + "\n\nThese are all forgiving and hard to kill!"
    
    elif any(word in message_lower for word in ['low light', 'dark', 'shade', 'no sun']):
        low_light = [name for name, data in PLANTS_DATABASE.items() if 'Low' in data['light']]
        return f"Plants that thrive in low light:\n\n" + '\n'.join([f"- {p}" for p in low_light[:5]]) + "\n\nPerfect for offices or rooms without windows!"
    
    elif any(word in message_lower for word in ['drought', 'forget to water', 'busy', 'travel']):
        drought_tolerant = [name for name, data in PLANTS_DATABASE.items() if data['water'] == 'Low']
        return f"Drought-tolerant plants for busy people:\n\n" + '\n'.join([f"- {p}" for p in drought_tolerant]) + "\n\nThese can go weeks without water!"
    
    elif any(word in message_lower for word in ['humid', 'bathroom', 'tropical']):
        humid_plants = [name for name, data in PLANTS_DATABASE.items() if 'High' in data['humidity']]
        return f"Plants that love humidity:\n\n" + '\n'.join([f"- {p}" for p in humid_plants]) + "\n\nPerfect for bathrooms or with a humidifier!"
    
    elif any(word in message_lower for word in ['yellow leaves', 'yellowing']):
        return "Yellow leaves usually indicate:\n\n- **Overwatering** - The most common cause. Let soil dry out more between waterings.\n- **Underwatering** - If leaves are crispy, water more frequently.\n- **Lack of nutrients** - Consider fertilizing during growing season.\n- **Natural aging** - Old leaves yellow and fall off naturally.\n\nCheck the soil moisture first!"
    
    elif any(word in message_lower for word in ['brown tips', 'brown edges']):
        return "Brown tips on leaves are usually caused by:\n\n- **Low humidity** - Mist leaves or use a humidifier\n- **Chemicals in water** - Use filtered or distilled water\n- **Underwatering** - Increase watering frequency\n- **Fertilizer burn** - Flush soil and reduce fertilizer\n\nTry using filtered water and increasing humidity!"
    
    elif any(word in message_lower for word in ['overwater', 'root rot', 'mushy']):
        return "Signs of overwatering:\n\n- Yellowing leaves\n- Mushy stems\n- Mold on soil surface\n- Root rot (brown, mushy roots)\n\n**To fix:**\n1. Stop watering immediately\n2. Remove from pot and check roots\n3. Cut off any rotted roots\n4. Repot in fresh, dry soil\n5. Wait until soil is dry before watering again"
    
    elif any(word in message_lower for word in ['list', 'all plants', 'what plants']):
        all_plants = list(PLANTS_DATABASE.keys())
        return "I can help you with these plants:\n\n" + '\n'.join([f"- {p}" for p in all_plants]) + "\n\nAsk me about any of these!"
    
    elif any(word in message_lower for word in ['hello', 'hi', 'hey']):
        return "Hello! I'm your plant care assistant. I can help you with:\n\n- Care tips for specific plants\n- Troubleshooting plant problems\n- Recommending plants for your conditions\n- Answering questions about light, water, humidity\n\nTry asking: 'How do I care for a Snake Plant?' or 'What plants are good for low light?'"
    
    else:
        return "I'm here to help with plant care! You can ask me about:\n\n- **Specific plants**: 'Tell me about Monstera'\n- **Care tips**: 'How do I care for Snake Plant?'\n- **Problems**: 'Why are my leaves turning yellow?'\n- **Recommendations**: 'What plants are good for beginners?'\n\nOr use the Plant Predictor to get personalized recommendations!"

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if email in users_db and users_db[email]['password'] == password:
            session['user'] = {'email': email, 'name': users_db[email]['name']}
            flash('Welcome back!', 'success')
            return redirect(url_for('predict_page'))
        else:
            flash('Invalid email or password.', 'error')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if email in users_db:
            flash('Email already registered.', 'error')
        else:
            users_db[email] = {'name': name, 'password': password}
            session['user'] = {'email': email, 'name': name}
            flash('Account created successfully!', 'success')
            return redirect(url_for('predict_page'))
    
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/predict-page')
@login_required
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    light = request.form.get('light')
    water = request.form.get('water')
    humidity = request.form.get('humidity')
    temperature = request.form.get('temperature')
    soil = request.form.get('soil')
    
    result = get_plant_recommendation(light, water, humidity, temperature, soil)
    return render_template('result.html', result=result)

@app.route('/chat')
@login_required
def chat_page():
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_api():
    data = request.json
    message = data.get('message', '')
    
    response = generate_chat_response(message)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 
// State Variables
let mealSequence = []; // Will eventually hold [BreakfastVector, LunchVector]
let currentMealVector = new Array(36).fill(0); // Starts as 36 zeros
let currentMealIndex = 0; // 0 = Breakfast, 1 = Lunch

// DOM Elements
const searchInput = document.getElementById('foodSearch');
const searchResults = document.getElementById('searchResults');
const notFoundMessage = document.getElementById('notFoundMessage');
const currentMealName = document.getElementById('currentMealName');
const mealItemsList = document.getElementById('mealItems');
const finishMealBtn = document.getElementById('finishMealBtn');
const predictBtn = document.getElementById('predictBtn');
const loading = document.getElementById('loading');
const resultArea = document.getElementById('resultArea');
const resultsBox = document.getElementById('results');

// ==========================================
// 1. SEARCH LOGIC
// ==========================================
let searchTimeout = null;

searchInput.addEventListener('input', (e) => {
    const query = e.target.value;
    clearTimeout(searchTimeout);
    
    if (query.length < 2) {
        searchResults.classList.add('d-none');
        notFoundMessage.classList.add('d-none');
        return;
    }

    searchTimeout = setTimeout(async () => {
        try {
            const response = await fetch(`/api/search?q=${query}`);
            const foods = await response.json();
            
            searchResults.innerHTML = ''; 
            
            if (foods.length === 0) {
                searchResults.classList.add('d-none');
                notFoundMessage.classList.remove('d-none'); 
            } else {
                notFoundMessage.classList.add('d-none');
                foods.forEach(food => {
                    const li = document.createElement('li');
                    li.className = 'list-group-item list-group-item-action cursor-pointer';
                    li.innerText = food;
                    li.style.cursor = 'pointer';
                    li.onclick = () => selectFood(food); 
                    searchResults.appendChild(li);
                });
                searchResults.classList.remove('d-none');
            }
        } catch (error) {
            console.error("Search failed", error);
        }
    }, 300);
});

// ==========================================
// 2. ADDING FOOD TO THE MEAL
// ==========================================
async function selectFood(foodName) {
    // Hide UI elements
    searchInput.value = ''; 
    searchResults.classList.add('d-none'); 
    
    try {
        // Fetch the 36 numbers for this food from the server
        const response = await fetch(`/api/get_vector?name=${encodeURIComponent(foodName)}`);
        const data = await response.json();

        if (data.status === "success") {
            // Add the new food's numbers to our current meal vector (Vector Addition)
            for (let i = 0; i < 36; i++) {
                currentMealVector[i] += data.vector[i];
            }

            // Remove the "Plate is empty" text if it's there
            const emptyText = document.getElementById('emptyMealText');
            if (emptyText) emptyText.remove();

            // Add the food name to the visible UI list
            const li = document.createElement('li');
            li.innerHTML = `✔️ ${foodName}`;
            mealItemsList.appendChild(li);

            // Enable the "Complete this Meal" button
            finishMealBtn.disabled = false;
        }
    } catch (error) {
        console.error("Failed to get food vector", error);
    }
}

// ==========================================
// 3. COMPLETING A MEAL
// ==========================================
finishMealBtn.addEventListener('click', () => {
    // 1. Save the mathematically combined meal to our sequence
    mealSequence.push([...currentMealVector]); 
    
    // 2. Reset the vector to zero for the next meal
    currentMealVector = new Array(36).fill(0);
    
    // 3. Clear the UI list
    mealItemsList.innerHTML = `<li id="emptyMealText">Plate is empty.</li>`;
    finishMealBtn.disabled = true;

    // 4. Move state forward
    currentMealIndex++;

    if (currentMealIndex === 1) {
        // Switch to Lunch mode
        currentMealName.innerText = "Secondo (Lunch)";
        currentMealName.style.color = "#6b8e23"; // Olive green
    } else if (currentMealIndex === 2) {
        // We have both meals! Disable inputs and enable AI
        currentMealName.innerText = "Meals Logged!";
        searchInput.disabled = true;
        searchInput.placeholder = "Ready for the AI Chef...";
        predictBtn.disabled = false;
    }
});

// ==========================================
// 4. PREDICTING THE NEXT MEAL
// ==========================================
predictBtn.addEventListener('click', async () => {
    predictBtn.disabled = true;
    document.getElementById('idleState').classList.add('d-none');
    resultArea.classList.add('d-none');
    loading.classList.remove('d-none');

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ meals: mealSequence })
        });

        const data = await response.json();

        loading.classList.add('d-none');
        resultArea.classList.remove('d-none');

        if (data.status === "success") {
            const formattedVector = data.ideal_nutrition.map(num => num.toFixed(2)).join(', ');
            
            resultsBox.innerHTML = `
                <h3 style="font-family: 'Playfair Display', serif; color: #c13a3a; margin-bottom: 15px;">
                    ${data.food_name}
                </h3>
                <small class="text-muted d-block mb-2">LSTM Target Vector:</small>
                <div class="data-box text-info p-2 rounded" style="font-size: 0.75rem;">
                    [ ${formattedVector} ]
                </div>
            `;
        } else {
            resultsBox.innerHTML = `<span class="text-danger">Error: ${data.error}</span>`;
        }

    } catch (error) {
        loading.classList.add('d-none');
        resultArea.classList.remove('d-none');
        resultsBox.innerHTML = `<span class="text-danger">Failed to connect to server.</span>`;
    }
});
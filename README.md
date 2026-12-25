# 🚁 Drone Fleet Mission Planner and Simulator

## 📌 Project Overview

The **Drone Fleet Mission Planner and Simulator** is an interactive web-based application developed using Python and Streamlit. It is designed to efficiently manage multiple drones, assign inspection tasks, and optimize flight routes while considering battery capacity, sensor requirements, flight distance, and restricted areas.

The application uses pathfinding algorithms and mathematical optimization techniques to generate efficient drone flight plans. It also supports dynamic mission replanning when unexpected events such as emergency tasks, blocked routes, or battery drops occur.

## ✨ Key Features

- **Drone Fleet Management:** Add and manage multiple drones with different speeds, battery levels, ranges, and sensor capabilities.
- **Task Assignment:** Assign inspection tasks based on sensor requirements and task priorities.
- **Route Optimization:** Uses the A* pathfinding algorithm to calculate efficient routes while avoiding obstacles.
- **Multi-Objective Optimization:** Uses Google OR-Tools CP-SAT solver to optimize task assignments based on priority, response time, and energy consumption.
- **No-Fly Zone Management:** Identifies restricted areas and ensures drones avoid blocked regions.
- **Collision Avoidance:** Detects potential drone flight conflicts and resolves them through departure delays.
- **Dynamic Mission Replanning:** Updates flight plans when emergency tasks, route blockages, or battery changes occur.
- **Flight Simulation:** Provides animated visualizations of drone movements and assigned routes.
- **Performance Comparison:** Compares Greedy and Optimized planning strategies using different performance metrics.
- **Results Export:** Allows users to download mission assignment results as a CSV file.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- Plotly
- Google OR-Tools
- A* Pathfinding Algorithm
- Constraint Programming (CP-SAT)

## 📊 Performance Metrics

The application evaluates mission performance using:

- Task Coverage Percentage
- Priority Coverage Percentage
- Priority-Weighted Response Time
- Mission Completion Time
- Total Flight Distance
- Battery Consumption
- Drone Separation Conflicts
- Constraint Violations

## 🚀 How to Run the Project

1. Clone the repository:

   ```bash
   git clone <your-repository-url>
   ```

2. Navigate to the project directory:

   ```bash
   cd <project-folder>
   ```

3. Install the required libraries:

   ```bash
   pip install streamlit pandas plotly ortools
   ```

4. Run the application:

   ```bash
   python -m streamlit run app.py
   ```

5. Open the local URL displayed in the terminal to access the application.

## 🎯 Project Objective

The main objective of this project is to develop an efficient and reliable drone fleet management system that improves mission planning, reduces unnecessary travel distance, prioritizes critical inspection tasks, and maintains safe flight operations through intelligent route planning and dynamic replanning.

## 🚀 Live Demo

Try the deployed application here:

🔗 **[Multi-Objective Autonomous Drone Fleet Mission Planning Simulator](https://multipurposedronesystem-8x6xcqytbgmcftmvtfig2o.streamlit.app/)**

Explore autonomous drone fleet management, intelligent task allocation, A* pathfinding, CP-SAT optimization, and dynamic mission replanning.

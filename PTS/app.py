import streamlit as st
import pandas as pd
import faiss
import matplotlib.pyplot as plt
import numpy as np
import openai
import os
import sys
import uuid
import requests
import hashlib
import re
import json
import pickle
from dotenv import load_dotenv
from datetime import timedelta


# Add the parent directory to Python path to find the agents module
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

load_dotenv(os.path.join(os.path.dirname(__file__), 'agent', '.env'))
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Create cache directory
CACHE_DIR = os.path.join(os.path.dirname(__file__), 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)

st.title('Project Predictive Analyzer')

@st.cache_data
def get_openai_embeddings(texts, model="text-embedding-3-small"):
    """Get embeddings from OpenAI with caching"""
    openai.api_key = os.getenv("OPENAI_API_KEY")
    response = openai.embeddings.create(input=texts, model=model)
    return [record.embedding for record in response.data]

def get_file_hash(uploaded_file):
    """Generate a hash of the uploaded file content"""
    uploaded_file.seek(0)  # Reset file pointer to beginning
    file_content = uploaded_file.read()
    uploaded_file.seek(0)  # Reset file pointer back to beginning
    return hashlib.md5(file_content).hexdigest()

def get_cache_file_path(file_hash):
    """Get the cache file path for a given file hash"""
    return os.path.join(CACHE_DIR, f"{file_hash}.pkl")

def load_from_cache(file_hash):
    """Load processed data from cache file"""
    cache_file = get_cache_file_path(file_hash)
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            return cached_data
        except Exception as e:
            st.warning(f"Error loading cache: {e}")
            return None
    return None

def save_to_cache(file_hash, data):
    """Save processed data to cache file"""
    cache_file = get_cache_file_path(file_hash)
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
        return True
    except Exception as e:
        st.error(f"Error saving cache: {e}")
        return False

def process_excel_file(uploaded_file):
    """Process Excel file with persistent disk-based caching"""
    # Generate file hash
    file_hash = get_file_hash(uploaded_file)
    
    # Try to load from cache first
    cached_data = load_from_cache(file_hash)
    if cached_data is not None:
        return cached_data
    
    # If not in cache, process the file
    try:
        # Get file content for processing
        uploaded_file.seek(0)
        file_content = uploaded_file.read()
        uploaded_file.seek(0)
        
        # Create a temporary file-like object from the content
        import io
        file_buffer = io.BytesIO(file_content)
        df = pd.read_excel(file_buffer)
        
        if 'Project description' in df.columns and 'Project Name' in df.columns:
            valid_rows = df[['Project description', 'Project Name']].dropna()
            descriptions = valid_rows['Project description'].astype(str).tolist()
            project_names = valid_rows['Project Name'].astype(str).tolist()
            
            # Get embeddings
            embeddings = get_openai_embeddings(descriptions)
            
            # Create FAISS index
            dimension = len(embeddings[0])
            index = faiss.IndexFlatL2(dimension)
            index.add(np.array(embeddings).astype('float32'))
            
            # Save to cache
            data = (df, index, project_names)
            save_to_cache(file_hash, data)
            
            return data
        else:
            return df, None, []
    except Exception as e:
        st.error(f'Error reading file: {e}')
        return None, None, []

def create_chat_session(user_id="thejani"):
    """Create a new chat session"""
    session_id = str(uuid.uuid4())
    url = f"http://127.0.0.1:8282/apps/agent/users/{user_id}/sessions/{session_id}"
    
    payload = {
        "state": {
            "key1": "value1",
            "key2": 42
        }
    }
    
    try:
        response = requests.post(url, json=payload, headers={'Content-Type': 'application/json'}, timeout=10)
        response.raise_for_status()
        return session_id
    except requests.exceptions.ConnectionError as e:
        st.error(f"Connection error: Please ensure the chat server is running on port 8282. Error: {e}")
        return None
    except requests.exceptions.Timeout as e:
        st.error(f"Request timeout: {e}")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error creating session: {e}")
        return None

def send_chat_message(text_input, user_id="thejani", session_id=None):
    """Send a chat message"""
    if session_id is None:
        session_id = str(uuid.uuid4())
    
    url = "http://127.0.0.1:8282/run"
    
    payload = {
        "appName": "agent",
        "userId": user_id,
        "sessionId": session_id,
        "newMessage": {
            "role": "user",
            "parts": [{
                "text": text_input
            }]
        }
    }
    
    try:
        response = requests.post(url, json=payload, headers={'Content-Type': 'application/json'}, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError as e:
        st.error(f"Connection error: Please ensure the chat server is running on port 8282. Error: {e}")
        return None
    except requests.exceptions.Timeout as e:
        st.error(f"Request timeout: {e}")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error sending chat message: {e}")
        return None



def calculate_weeks_worked(df):
    groupedProjects=df.groupby('Project Name')
    weeks_worked=groupedProjects['Week Start Date'].nunique()
    return weeks_worked

def get_average_duration(weeks_worked,selected_projects):
    selected_weeks_worked=weeks_worked.loc[selected_projects]
    average_duration=selected_weeks_worked.mean()
    return average_duration

def get_cumulative_duration_all(df,projects):
    filtered_df=df[df['Project Name'].isin(projects)]
    cumulative_duration=filtered_df['Billable Week Total Hr'].sum()
    return cumulative_duration

def get_cumulative_duration_resource_groups(df,projects,resource_groups):
    filtered_df=df[df['Project Name'].isin(projects) & df['Resource Group'].isin(resource_groups)]
    cumulative_duration=filtered_df['Billable Week Total Hr'].sum()
    return cumulative_duration

def get_average_hours_selected_resource_groups(df,projects,resource_groups):
    filtered_df=df[df['Project Name'].isin(projects) & df['Resource Group'].isin(resource_groups)]
    average_hours=filtered_df['Billable Week Total Hr'].mean()
    return average_hours

def get_project_min_max_date(df,projects):
    project_dates=df[df['Project Name'].isin(projects)]['Week Start Date']
    project_min_date=project_dates.min()
    project_max_date=project_dates.max()
    return project_min_date,project_max_date

def get_scaled_dates(df, resource_groups, project_min_date, project_max_date, average_duration, selected_projects):
    total_weeks=(project_max_date-project_min_date).days/7
    # st.write(f"Total weeks: {total_weeks}")

    # Create a copy of the dataframe to avoid modifying the original
    result_df = df.copy()
    
    # Calculate Week Number only for selected projects
    mask = result_df['Project Name'].isin(selected_projects)
    result_df.loc[mask, 'Week Number'] = ((result_df.loc[mask, 'Week Start Date'] - project_min_date).dt.days / 7).astype(int) + 1
    
    # Calculate Scaled Week Start Date only for selected projects
    result_df.loc[mask, 'Scaled Week Start Date'] = ((result_df.loc[mask, 'Week Number'] - 1) / total_weeks) * average_duration + 1
    
    # st.write(f"Week Number for selected projects: {result_df.loc[mask, 'Week Number']}")

    return result_df
def filter_data(df,resource_groups,projects):
    filtered_df=df[df['Project Name'].isin(projects) & df['Resource Group'].isin(resource_groups)]
    return filtered_df

def count_pts_projects(scaled_dates,projects,resource_groups):
    resource_group_data=df[(df['Project Name'].isin(projects)) & 
    (df['Week Start Date'].notna()) & 
    (df['Resource Group'].isin(resource_groups))]

    num_pts_projects=resource_group_data['Project Name'].nunique()
    return num_pts_projects

def get_average_hours_selected(df,projects,resource_groups,average_duration,project_min_date,project_max_date,scaled_dates):
    resource_group_data=filter_data(df,resource_groups,projects)
    num_pts_projects=count_pts_projects(scaled_dates,projects,resource_groups)
    grouped_data=scaled_dates.groupby('Scaled Week Start Date')
    average_billable_hours=grouped_data['Billable Week Total Hr'].sum()/num_pts_projects
    sum_avg_billable_hours=average_billable_hours.sum()
    return sum_avg_billable_hours

def count_different_resource_groups(df, projects):
    """Count the number of different resource groups in the selected projects"""
    filtered_df = df[df['Project Name'].isin(projects)]
    unique_resource_groups = filtered_df['Resource Group'].nunique()
    return unique_resource_groups

def get_list_of_selected_projects(projects):
    """Get the list of selected projects"""
    return projects

def calculate_actual_duration(df, projects):
    """Calculate the actual duration of selected projects in weeks"""
    filtered_df = df[df['Project Name'].isin(projects)]
    project_min_date, project_max_date = get_project_min_max_date(df, projects)
    actual_duration = (project_max_date - project_min_date).days / 7
    return actual_duration
    


uploaded_file = st.file_uploader('Upload an XLSX file to preview its data', type=['xlsx'])
df = None
index = None
project_names = []

if uploaded_file is not None:
    # Process file with caching
    df, index, project_names = process_excel_file(uploaded_file)
    
    if df is not None:
        st.write('Preview of uploaded data:')
        st.dataframe(df,use_container_width=True,hide_index=True)
        
        # if index is not None:
            # st.success(f"✅ File processed successfully! {len(project_names)} projects loaded with embeddings.")
            

st.write('---')
st.header('Find Similar Projects')
new_description = st.text_area('Enter a new project description to find similar projects:')
similarity_threshold = 0.7

if st.button('Find Similar Projects'):
    if not new_description.strip():
        st.warning('Please enter a project description.')
    elif index is None or df is None:
        st.warning('Please upload a valid Excel file with a "Project description" column.')
    else:
        with st.spinner('Finding similar projects...'):
            try:
                # Get embedding for new description
                new_embedding = np.array(get_openai_embeddings([new_description])).astype('float32')
                total_projects = len(project_names)
                D, I = index.search(new_embedding, total_projects)
                seen = set()
                unique_similar_projects = []
                for idx, dist in zip(I[0], D[0]):
                    if idx < total_projects and dist <= similarity_threshold:
                        name = project_names[idx]
                        if name not in seen:
                            unique_similar_projects.append(name)
                            seen.add(name)
                if unique_similar_projects:
                    selected_projects = unique_similar_projects
                #     # st.success(f'Found {len(unique_similar_projects)} similar project(s):')
                #     selected_projects = st.multiselect(
                #         'Select similar projects:',
                #         unique_similar_projects,
                #         default=unique_similar_projects
                #     )
                if selected_projects:
                    st.session_state['selected_projects'] = selected_projects
                else:
                    st.info("No similar projects found within the given similarity threshold.")
            except Exception as e:
                st.error(f'Error finding similar projects: {e}')


if 'selected_projects' in st.session_state and df is not None:
    selected_project_names = st.session_state['selected_projects']
    selected_project_descriptions = [
        df[df['Project Name'] == name]['Project description'].values[0]
        for name in selected_project_names
    ]
    st.write('---')
    st.header('Selected Projects')
    # st.write("You have selected the following projects:")
    # for name, description in zip(selected_project_names, selected_project_descriptions):
    #     st.write(f"**{name}**: {description}")
    
    # Print all variables as a single string
    combined_string = f"New Project Description: {new_description}\nSelected Project Names: {selected_project_names}\nSelected Project Descriptions: {selected_project_descriptions}"
    print(combined_string)
    
    # Create chat session and send message
    session_id = create_chat_session()
    if session_id:
        # st.success(f"Chat session created with ID: {session_id}")
        chat_response = send_chat_message(combined_string, session_id=session_id)
        if chat_response:
            # st.success("Message sent to chat successfully!")
            # st.json(chat_response)
            try:
        # Extract the raw JSON string inside the code block from the chat_response
                raw_text = chat_response[0]["content"]["parts"][0]["text"]

                # Extract JSON inside ```json ... ```
                match = re.search(r"```json\s*(\{.*\})\s*```", raw_text, re.DOTALL)
                if match:
                    json_str = match.group(1)
                    data = json.loads(json_str)
                    selected_projects = data.get("selected_projects", [])
                else:
                    selected_projects = []

                # Show multiselect dropdown with extracted projects
              # Unique list of project names from the DataFrame
                project_list = sorted(df['Project Name'].unique())
                col1, col2 = st.columns(2)
                with col1:

                # Show multiselect with all unique projects, default as selected_projects
                    selected = st.multiselect(
                        "Select Projects",
                        project_list,
                        default=selected_projects
                    )

                # Use the currently selected projects from the widget
                current_selected_projects = selected

                filtered_df = df[df['Project Name'].isin(current_selected_projects)]

                # Step 4: Get unique Resource Groups from filtered data
                resource_groups = sorted(filtered_df['Resource Group'].unique())
                with col2:

                # Step 5: Let user select Resource Groups from filtered list
                    selected_resource_groups = st.multiselect(
                        "Select Resource Groups",
                        resource_groups
                    )

                if current_selected_projects and selected_resource_groups:
                    weeks_worked=calculate_weeks_worked(df)
                    # st.write(f"Weeks worked: {weeks_worked}")

                    average_duration=get_average_duration(weeks_worked,current_selected_projects)
                    # st.write(f"Average duration: {average_duration}")

                    cumulative_duration=get_cumulative_duration_all(df,current_selected_projects)
                    # st.write(f"Cumulative duration: {cumulative_duration}")

                    cumulative_duration_resource_groups=get_cumulative_duration_resource_groups(df,current_selected_projects,selected_resource_groups)
                    # st.write(f"Cumulative duration resource groups: {cumulative_duration_resource_groups}")

                    average_hours_selected_resource_groups=get_average_hours_selected_resource_groups(df,current_selected_projects,selected_resource_groups)
                    # st.write(f"Average hours selected resource groups: {average_hours_selected_resource_groups}")

                    project_min_date,project_max_date=get_project_min_max_date(df,current_selected_projects)
                    # st.write(f"Project min date: {project_min_date}")
                    # st.write(f"Project max date: {project_max_date}")

                    scaled_dates=get_scaled_dates(df, selected_resource_groups, project_min_date, project_max_date, average_duration, current_selected_projects)
                    # st.dataframe(scaled_dates)

                    average_hours_selected=get_average_hours_selected(df,current_selected_projects,selected_resource_groups,average_duration,project_min_date,project_max_date,scaled_dates)

                    num_resource_groups = count_different_resource_groups(df, current_selected_projects)

                    selected_projects_list = get_list_of_selected_projects(current_selected_projects)

                    st.write("Model Project Statistics")

                    static_table_data={
                        "Metric:": [
                            "Average duration of similar projects",
                            "Cumulative total hours of all Resource Groups for all selected projects",
                            "Cumulative total hours of selected Resource Groups for all selected projects",
                            "Average hours of selected Resource Groups for all selected projects",
                            "Number of different resource groups in the selected projects",
                            "List of selected projects",
                        ],
                        "Value:": [
                            average_duration,
                            cumulative_duration,
                            cumulative_duration_resource_groups,
                            average_hours_selected_resource_groups,
                            num_resource_groups,
                            selected_projects_list
                        ]
                    }

                    static_table=pd.DataFrame(static_table_data)
                    st.dataframe(static_table, hide_index=True,use_container_width=True)
                    

                    # plot_col1,plot_col2=st.columns(2)

                    # with plot_col1:
                    st.write(f"Plot 1: Historical Utilization Timeline of the Resource Group :{selected_resource_groups}")

                    selected_projects=list(current_selected_projects)
                    project_name_to_number=dict(zip(df['Project Name'],df['Project Name']))
                    # project_name_to_number=dict(zip(df['Project Name'],df['Project ID']))

                    fig1,ax1=plt.subplots(figsize=(12,10))

                    y_labels=[]
                    project_indices={}
                    color_list=[]

                    for idx,project_name in enumerate(selected_projects):
                        project_number=project_name_to_number.get(project_name,f'unknown-{idx}')
                        y_labels.append(project_number)
                        project_indices[project_name]=idx
                        color=plt.cm.tab10(idx % 10)
                        color_list.append(color)

                        # Filter data for this project and selected resource groups only
                        project_resource_data = scaled_dates[
                            (scaled_dates['Project Name'] == project_name) & 
                            (scaled_dates['Resource Group'].isin(selected_resource_groups))
                        ]
                        
                        # Only plot if there's data for the selected resource groups on this project
                        if not project_resource_data.empty:
                            plt.plot(project_resource_data['Scaled Week Start Date'],[idx]*len(project_resource_data),'o',color=color,label=project_number)

                    plt.ylabel("Projects")   
                    plt.xlabel("Scaled Duration (weeks)")
                    plt.yticks(np.arange(len(y_labels)),y_labels,rotation=45)
                    plt.grid(True)
                    plt.xlim(0,average_duration)
                    plt.tight_layout(pad=4.0)

                    ax=plt.gca()
                    major_xticks=ax.get_xticks()
                    minor_xticks=[]
                    for i in range(len(major_xticks)-1):
                        minor_xticks.extend([major_xticks[i] + j for j in range(1,5)])

                    ax.set_xticks(minor_xticks)
                    ax.tick_params(axis='x',which='minor',labelsize=5)

                    st.pyplot(fig1)

                    st.write(f"Average hours Utilized by Sample Projects for the Resource Group: {selected_resource_groups}")

                    # Filter data for selected resource groups only
                    filtered_data = scaled_dates[scaled_dates['Resource Group'].isin(selected_resource_groups)]
                    grouped_data = filtered_data.groupby('Scaled Week Start Date')

                    num_pts_projects=count_pts_projects(scaled_dates,current_selected_projects,selected_resource_groups)

                    # Calculate average billable hours from selected resource groups only
                    average_billable_hours=grouped_data['Billable Week Total Hr'].sum()/num_pts_projects
                    # Count unique resources from selected resource groups only
                    num_resources=grouped_data['EMPID'].nunique()

                    fig,ax1=plt.subplots(figsize=(12,10))
                    
                    # Filter out NaN values and plot only valid data points
                    valid_mask = ~np.isnan(average_billable_hours.values) & (average_billable_hours.values > 0)
                    if valid_mask.any():
                        valid_indices = average_billable_hours.index[valid_mask]
                        valid_values = average_billable_hours.values[valid_mask]
                        
                        # Plot each continuous segment separately to avoid connecting across gaps
                        start_idx = 0
                        for i in range(1, len(valid_indices)):
                            # Check if there's a gap (more than 1 week difference)
                            if valid_indices[i] - valid_indices[i-1] > 1:
                                # Plot the segment up to the gap
                                segment_indices = valid_indices[start_idx:i]
                                segment_values = valid_values[start_idx:i]
                                if len(segment_indices) > 1:
                                    ax1.plot(segment_indices, segment_values, 'o-', color='tab:blue', markersize=6)
                                else:
                                    ax1.plot(segment_indices, segment_values, 'o', color='tab:blue', markersize=6)
                                start_idx = i
                        
                        # Plot the last segment
                        if start_idx < len(valid_indices):
                            segment_indices = valid_indices[start_idx:]
                            segment_values = valid_values[start_idx:]
                            if len(segment_indices) > 1:
                                ax1.plot(segment_indices, segment_values, 'o-', color='tab:blue', markersize=6)
                            else:
                                ax1.plot(segment_indices, segment_values, 'o', color='tab:blue', markersize=6)
                        
                        # Add label only once
                        ax1.plot([], [], 'o-', color='tab:blue', label='Average Billable Hours')
                    
                    ax1.set_xlabel('Scaled Week Start Date')
                    ax1.set_ylabel('Average Billable Hours', color='tab:blue')
                    ax1.grid(True)
                    ax1.set_xlim(0,average_duration)
                    ax1.legend(loc='upper left')

                    ax2=ax1.twinx()
                    ax2.bar(num_resources.index,num_resources.values,alpha=0.3,label='Number of Resources',color='tab:orange')
                    ax2.set_ylabel('Number of Resources', color='tab:orange')
                    ax2.legend(loc='upper right')

                    st.pyplot(fig)
                    
                    # Only show projections after plots are displayed
                    st.write("---")
                    st.write("Projections")
                    total_duration_input=st.text_input("Estimated total duration of new projects (weeks): ","60")

                    if st.button("Calculate Projections"):
                        total_duration=int(total_duration_input)
                        
                        # Calculate actual duration of selected projects
                        actual_duration = calculate_actual_duration(df, current_selected_projects)
                        
                        average_hours_for_resource_groups=((average_hours_selected_resource_groups*average_duration)/cumulative_duration_resource_groups)*total_duration
                        duration_of_scaled_week_start_date=(actual_duration/average_duration)*average_duration
                        
                        # Display projection results in a box
                        st.subheader("Projection Results")
                        st.info(f"**Projected Hours for Resource Groups:** {average_hours_for_resource_groups:.1f} hours")
                        st.info(f"**Scaled Week Duration:** {duration_of_scaled_week_start_date:.1f} weeks")
            

                # st.write("You selected:", selected)

            except Exception as e:
                st.error(f"Error parsing selected projects: {e}")
        else:
            st.error("Failed to send message to chat")
    else:
        st.error("Failed to create chat session") 

    # Projections section - displays after plots regardless of selections

        

    # Get durations for all resource groups in selected projects
    

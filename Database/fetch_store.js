const axios = require('axios');
const { MongoClient } = require('mongodb');

const uri = 'mongodb://127.0.0.1:27017';
const client = new MongoClient(uri);

async function fetchAndStore() {
  try {
    await client.connect();
    const db = client.db('energyDB');
    const readings = db.collection('readings');

    console.log('Fetching data...');
    const response = await axios.get('http://10.15.42.176/api/readings', { timeout: 15000 });
    const data = response.data;

if (data.voltage && data.current) {
  const count = await readings.countDocuments();  // get current count
  await readings.insertOne({
    index: count + 1,             // sequential index
    voltage: data.voltage,
    current: data.current,
    timestamp: new Date()
  });

      console.log('Data inserted:', data);
    } else {
      console.log('Invalid data:', data);
    }
  } catch (error) {
    console.error('Error:', error.message);
  }
}

async function main() {
  await client.connect();
  console.log('Connected to MongoDB');
  const interval = 15000; // 15 seconds

  setInterval(fetchAndStore, interval);
}

main().catch(err => console.error(err));

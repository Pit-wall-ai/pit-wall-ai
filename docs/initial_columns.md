1. drivers.json (12 colonnes)
meeting_key, session_key, driver_number, broadcast_name, full_name, name_acronym, team_name, team_colour, first_name, last_name, headshot_url, country_code

2. starting_grid.json (5 colonnes)
position, driver_number, lap_duration, meeting_key, session_key

3. session_result.json (11 colonnes)
position, driver_number, number_of_laps, points, dnf, dns, dsq, duration, gap_to_leader, meeting_key, session_key

4. laps.json (16 colonnes)
meeting_key, session_key, driver_number, lap_number, date_start, duration_sector_1, duration_sector_2, duration_sector_3, i1_speed, i2_speed, is_pit_out_lap, lap_duration, segments_sector_1, segments_sector_2, segments_sector_3, st_speed

5. stints.json (8 colonnes)
meeting_key, session_key, stint_number, driver_number, lap_start, lap_end, compound, tyre_age_at_start

6. pit.json (8 colonnes)
date, session_key, lap_number, lane_duration, stop_duration, pit_duration, meeting_key, driver_number

7. position.json (5 colonnes)
date, session_key, meeting_key, driver_number, position

8. intervals.json (6 colonnes)
date, session_key, driver_number, meeting_key, gap_to_leader, interval

9. overtakes.json (6 colonnes)
meeting_key, session_key, overtaking_driver_number, overtaken_driver_number, date, position

10. race_control.json (11 colonnes)
meeting_key, session_key, date, driver_number, lap_number, category, flag, scope, sector, qualifying_phase, message

11. team_radio.json (5 colonnes)
meeting_key, session_key, driver_number, date, recording_url

12. weather.json (10 colonnes)
date, session_key, meeting_key, wind_direction, air_temperature, humidity, pressure, rainfall, wind_speed, track_temperature
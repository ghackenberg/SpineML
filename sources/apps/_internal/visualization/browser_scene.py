"""Schematische Fabrikgeometrie und echte Laufzeitzustände für den Browser."""

MAX_SCENE_OBJECTS = 600


class BrowserScene:
    def __init__(self, sim_layout, sim_scenario):
        self.layout = sim_layout
        self.jobs = [job for order in sim_scenario.sim_orders for job in order.sim_jobs]
        self.objects = []
        self.stores = []
        self.machines = []
        self.robots = []
        storage_y = sim_layout.sim_main_robot.calculate_storage_y_position()
        self._store(sim_layout.store_start, [0, -storage_y, 0.5], [3, 1, 1], "#eab308")
        self._store(sim_layout.store_end, [0, storage_y, 0.5], [3, 1, 1], "#eab308")
        self._box("rail:main", "rail", [0, 0, 2.5], [0.18, 2 * storage_y, 0.18], "#b91c1c", "Hauptportal")
        for side, y in (("start", -storage_y), ("end", storage_y)):
            self._box("post:" + side, "rail", [0, y, 1.625], [0.18, 0.18, 1.5], "#b91c1c", "Hauptportal")
        self.robots.append(("robot:main", "Hauptroboter", sim_layout.sim_main_robot, "#dc2626"))
        for index, corridor in enumerate(sim_layout.sim_corridors):
            y = sim_layout.sim_main_robot.calculate_corridor_y_position(index)
            self._store(corridor.store_main, [0, y, 0.5], [0.85, 0.9, 1], "#f59e0b")
            self._store(corridor.store_left, [1, y, 0.5], [0.85, 0.9, 1], "#f59e0b")
            self._store(corridor.store_right, [-1, y, 0.5], [0.85, 0.9, 1], "#f59e0b")
            self._box(f"post:{index}:main", "rail", [0, y, 1.625], [0.18, 0.18, 1.5], "#b91c1c", corridor.corridor.name)
            for side, arm, direction in (("left", corridor.sim_arm_left, 1), ("right", corridor.sim_arm_right, -1)):
                if not arm.sim_machines:
                    continue
                length = len(arm.sim_machines) * 2 + 0.26
                center = (0.86 + length / 2) * direction
                self._box(f"rail:{index}:{side}", "rail", [center, y, 2.5], [length, 0.18, 0.18],
                          "#15803d", f"{corridor.corridor.name} · {side}")
                self._box(f"post:{index}:{side}", "rail", [direction, y, 1.625], [0.18, 0.18, 1.5],
                          "#15803d", f"{corridor.corridor.name} · {side}")
                self.robots.append((f"robot:{index}:{side}",
                                    f"{corridor.corridor.name} · {arm.sim_arm_robot.label}",
                                    arm.sim_arm_robot, "#16a34a"))
                for machine_index, machine in enumerate(arm.sim_machines):
                    x = arm.sim_arm_robot.compute_machine_x(machine_index)
                    position = [x, y, 0.7]
                    self.machines.append((machine, position))
                    self._store(machine.store_in, [x, y - 0.43, 0.5], [0.6, 0.32, 1], "#94a3b8")
                    self._store(machine.store_out, [x, y + 0.43, 0.5], [0.6, 0.32, 1], "#64748b")
        points = [item["position"] for item in self.objects] + [position for _, position in self.machines]
        self.bounds = {"min": [min(point[0] for point in points) - 2, -storage_y - 2, 0],
                       "max": [max(point[0] for point in points) + 2, storage_y + 2, 3.2]}

    def _box(self, identifier, kind, position, size, color, label):
        self.objects.append({"id": identifier, "kind": kind, "position": position,
                             "size": size, "color": color, "label": label, "state": ""})

    def _store(self, store, position, size, color):
        identifier = f"store:{len(self.stores)}"
        self.stores.append((identifier, store, position, size))
        self._box(identifier, "store", position, size, color, store.name())

    @staticmethod
    def robot_position(robot, now):
        # Dieselben Funktionen wie in Salabims eigener Animation, ohne
        # Extrapolation über die tatsächlich laufende Bewegung hinaus.
        t = min(max(now, float(robot.t)), float(robot.next_t))
        return [float(robot.x_func(t)), float(robot.y_func(t)), float(robot.z_func(t))]

    def snapshot(self, now):
        objects = [dict(item) for item in self.objects]
        by_id = {item["id"]: item for item in objects}
        job_positions = {}
        for identifier, store, position, size in self.stores:
            items = store.as_list()
            by_id[identifier]["state"] = f"{len(items)} Jobs"
            by_id[identifier]["detail"] = {"belegt": len(items), "kapazitaet": float(store.capacity())}
            columns = max(1, int(size[0] / 0.22))
            rows = max(1, int(size[1] / 0.22))
            for index, job in enumerate(items):
                column, row = index % columns, (index // columns) % rows
                level = index // (columns * rows)
                job_positions[id(job)] = [position[0] + (column - (columns - 1) / 2) * 0.22,
                                          position[1] + (row - (rows - 1) / 2) * 0.22,
                                          position[2] + size[2] / 2 + 0.12 + level * 0.22]
        for machine, position in self.machines:
            state = str(machine.state.get())
            color = "#22c55e" if state == "processing" else "#60a5fa"
            if state in ("mounting", "unmounting"):
                color = "#f59e0b"
            objects.append({"id": "machine:" + machine.policy_id, "kind": "machine", "position": position,
                            "size": [0.65, 0.65, 1.4], "color": color,
                            "label": machine.machine.name, "state": state})
            if machine.current_job is not None:
                job_positions.setdefault(id(machine.current_job), [position[0], position[1], 1.55])
        for identifier, label, robot, color in self.robots:
            position = self.robot_position(robot, now)
            objects.append({"id": identifier, "kind": "robot", "position": position,
                            "size": [0.5, 0.5, 0.5], "color": color, "label": label,
                            "state": str(robot.state_move.get()) + " / " + str(robot.state_load.get())})
            if robot.current_job is not None:
                job_positions.setdefault(id(robot.current_job), [position[0], position[1], max(0.12, position[2] - 0.4)])
        for job in self.jobs:
            state = str(job.general_state.get())
            color = "#ef4444" if state == "scrap" else "#fb923c" if state == "defect" else "#facc15"
            if job.completed_time is not None and state == "intact":
                color = "#22c55e"
            position = job_positions.get(id(job))
            objects.append({"id": f"job:{job.order.name}:{job.number}", "kind": "job",
                            "position": position, "position_known": position is not None,
                            "size": [0.18, 0.18, 0.18], "color": color,
                            "label": f"{job.order.name}:{job.number}", "state": state,
                            "detail": {"ort": str(job.location), "freigegeben": bool(job.released),
                                       "fertig": job.completed_time is not None, "herabgestuft": bool(job.downgraded)}})
        completed = sum(job.completed_time is not None for job in self.jobs)
        hidden = max(0, len(objects) - MAX_SCENE_OBJECTS)
        return {"schema_version": 1, "time": float(now), "bounds": self.bounds,
                "objects": objects[:MAX_SCENE_OBJECTS], "hidden_objects": hidden,
                "counts": {"total_jobs": len(self.jobs), "completed_jobs": completed,
                           "unfinished_jobs": len(self.jobs) - completed,
                           "position_unknown_jobs": sum(id(job) not in job_positions for job in self.jobs)}}
